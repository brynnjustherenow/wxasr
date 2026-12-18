//! Standalone speaker diarization (who spoke when) on a second GGUF model,
//! merged into ASR transcripts after the fact.
//!
//! transcribe-cpp 0.4.1 runs independent diarize models (`diarize_session()`);
//! the directory's one is NVIDIA's streaming Sortformer 4-spk (≤4 speakers,
//! English-trained). A diarize run's `speaker_id` is only self-consistent
//! **within one run**: overlapping runs may number the same person
//! differently, so callers diarize one window and keep its turns on that
//! window's timeline (the unified-layer backend re-runs a rolling session
//! window at every commit to keep ids stable across segments).
//!
//! transcribe-cpp 0.6 also streams a diarize model, and a stream keeps one
//! id space for its whole length: [`crate::StreamingDiarizer`] wraps that,
//! and the unified-layer backend makes it its default. The offline run here
//! stays as the fallback (no GPU, a model that does not stream, a stream
//! that died) and is on its way out.
//!
//! The library's merge contract is timestamps: turns carry millisecond
//! spans, the ASR side carries timed rows, and [`assign_speakers`] joins
//! them. A model without any timing (qwen3-asr answers exactly one segment
//! per clip however many people spoke in it) has no rows to join, so its
//! clips go through [`split_transcript`] instead: the clip is cut where the
//! turns say the speaker changed and each piece is transcribed on its own,
//! one speaker-attributed segment per piece. A timed model keeps its own
//! rows and only re-cuts the segments that straddle a change
//! ([`resplit_mixed_segments`]); [`SpeakerSplit`] picks the strategy, with
//! [`speaker_split_for`] as the header-only guess before a load.

use std::path::Path;

use eyre::{Context, Result};
use transcribe_cpp::{
    Backend, DiarizeExtension, DiarizeOptions, Model, ModelOptions, SortformerDiarizeOptions,
    SortformerPreset,
};

use crate::gguf_meta::GgufMeta;
use crate::gguf_session::{QUIET_SPAN_SAMPLES, quietest_span, sample_offset_ms};
use crate::local_transcriber::{Device, init_backends};
use crate::transcript::{Transcript, TranscriptSegment};

/// One speaker turn: 1-based `speaker` over `[start_ms, end_ms]`, as one
/// diarize run reported it — relative to **that run's pcm**, not the session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerTurn {
    pub start_ms: i64,
    pub end_ms: i64,
    pub speaker: u32,
    /// The turn's probability mass where a model reports one. Standalone
    /// Sortformer runs leave it unset (NaN): the native product thresholds
    /// per-frame probabilities internally and emits binary turns, so this is
    /// only a deterministic tie-break for [`assign_speakers`].
    pub p: f32,
}

/// The engine's diarize model: a second native model next to the ASR one,
/// with its own compute lock, loaded and run only on the engine thread.
///
/// Deprecated: the offline diarizer is on its way out. A session streams a
/// diarizer of its own instead ([`crate::StreamingDiarizer`], whose speaker
/// ids hold for a whole session); this stays as that stream's fallback and
/// for one-shot clips.
pub struct Diarizer {
    session: transcribe_cpp::DiarizeSession,
    /// `speaker` is in `[1, max_speakers]`; the truth after load.
    max_speakers: i32,
}

impl Diarizer {
    /// Loads a diarize model — the library's own flow, no extra gating: load
    /// the weights, ask `diarize_info` (the truth: a model without the
    /// DIARIZE role answers an error here), open one session for its
    /// lifetime. A GPU load failure retries on the CPU, as the ASR model's
    /// loader does.
    pub fn load(path: &Path, device: Device) -> Result<Self> {
        let backend = match init_backends(device)? {
            Backend::Cpu => Backend::Cpu,
            _ => match Self::load_on(path, Backend::Auto) {
                Ok(diarizer) => return Ok(diarizer),
                Err(error) => {
                    tracing::warn!(
                        error = format!("{error:#}"),
                        "could not load the diarize model on the GPU; loading it on the CPU"
                    );
                    Backend::Cpu
                }
            },
        };
        Self::load_on(path, backend)
    }

    fn load_on(path: &Path, backend: Backend) -> Result<Self> {
        let model = Model::load_with(
            path,
            &ModelOptions {
                backend,
                ..Default::default()
            },
        )
        .with_context(|| format!("could not load the diarize model {}", path.display()))?;
        let info = model
            .diarize_info()
            .with_context(|| format!("{} has no diarize role", path.display()))?;
        let session = model
            .diarize_session()
            .context("could not open a diarize session")?;
        tracing::info!(
            backend = ?backend,
            max_speakers = info.max_speakers,
            "loaded diarize model"
        );
        Ok(Self {
            session,
            max_speakers: info.max_speakers,
        })
    }

    /// The largest speaker id a run may report.
    pub fn max_speakers(&self) -> i32 {
        self.max_speakers
    }

    /// Diarizes one 16 kHz mono clip; turns are relative to `pcm`'s start.
    /// Runs on the engine thread, so it never overlaps an ASR run on the GPU.
    /// The operating point is the library's offline-file preset
    /// (`VeryHighLatency`, ~30.4 s lookahead) — our runs are batch windows,
    /// not realtime feeds; input length is unbounded (the native forward
    /// chunks internally).
    pub fn run(&mut self, pcm: &[f32]) -> Result<Vec<SpeakerTurn>> {
        let options = DiarizeOptions {
            family: Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
                preset: Some(SortformerPreset::VeryHighLatency),
            })),
        };
        let segments = self
            .session
            .run(pcm, &options)
            .context("diarize run failed")?;
        Ok(segments
            .into_iter()
            .filter_map(|segment| {
                let speaker = u32::try_from(segment.speaker_id).ok()?;
                (segment.speaker_id > 0).then_some(SpeakerTurn {
                    start_ms: segment.t0_ms,
                    end_ms: segment.t1_ms,
                    speaker,
                    p: segment.p,
                })
            })
            .collect())
    }
}

/// Merges diarize `turns` into a transcript's segments: each segment takes
/// the speaker whose turns overlap it longest in total, ties going to the
/// larger probability mass. Both timelines must share one origin (the clip
/// the turns were run on and the clip the segments were transcribed from are
/// the same, or the caller shifted them to agree). Words never get a speaker;
/// a whole-span speaker is the reader's roll-up, not this merge's.
pub fn assign_speakers(transcript: &mut Transcript, turns: &[SpeakerTurn]) {
    for segment in &mut transcript.segments {
        // No overlapping turn keeps the model's own label, if it had one.
        segment.speaker = speaker_for(segment.start_ms, segment.end_ms, turns).or(segment.speaker);
    }
}

/// The speaker `turns` attribute to `[start_ms, end_ms]`: largest total
/// overlap wins, `p` breaks exact ties; no overlap, `None`.
fn speaker_for(start_ms: i64, end_ms: i64, turns: &[SpeakerTurn]) -> Option<u32> {
    speaker_for_iter(start_ms, end_ms, turns.iter())
}

/// [`speaker_for`] over any turn sequence, taken in the order given: that
/// order decides which speaker an exact tie lands on, so a caller passing a
/// subset passes it in the original order.
fn speaker_for_iter<'a>(
    start_ms: i64,
    end_ms: i64,
    turns: impl Iterator<Item = &'a SpeakerTurn>,
) -> Option<u32> {
    // (speaker, total overlap ms, total p); at most `max_speakers` rows.
    let mut totals: Vec<(u32, i64, f32)> = Vec::new();
    for turn in turns {
        let overlap = turn.end_ms.min(end_ms) - turn.start_ms.max(start_ms);
        if overlap <= 0 {
            continue;
        }
        // NaN is "unset": it must never outrank a real probability.
        let p = if turn.p.is_nan() { 0.0 } else { turn.p };
        match totals
            .iter_mut()
            .find(|(speaker, _, _)| *speaker == turn.speaker)
        {
            Some((_, overlap_sum, p_sum)) => {
                *overlap_sum += overlap;
                *p_sum += p;
            }
            None => totals.push((turn.speaker, overlap, p)),
        }
    }
    totals
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(a.2.total_cmp(&b.2)))
        .map(|(speaker, _, _)| speaker)
}

/// How much audio a speaker piece spans at minimum: below this a turn change
/// is more plausibly a diarize flicker than a real interjection, so the piece
/// merges into its neighbour instead of standing alone.
const MIN_PIECE_MS: i64 = 600;
/// How far a cut between two pieces may slide to land in the quietest span,
/// so it does not slice a word in half: 250 ms each way.
const SNAP_RADIUS_SAMPLES: usize = 250 * 16;

/// One speaker-homogeneous piece of a clip: the dominant diarize speaker over
/// `[start_ms, end_ms]`, `None` where no turn reached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeakerChunk {
    pub start_ms: i64,
    pub end_ms: i64,
    pub speaker: Option<u32>,
}

/// Cuts `[0, len_ms]` into speaker-homogeneous pieces by `turns`: every
/// stretch between turn boundaries takes its dominant speaker
/// ([`speaker_for`]), stretches of one speaker merge, and pieces shorter than
/// `min_piece_ms` — turn flicker, brief unattributed gaps — merge into their
/// previous neighbour (a short head into the next one). Degenerate turns
/// never contribute; no turn at all leaves one unattributed piece.
pub fn speaker_chunks(len_ms: i64, turns: &[SpeakerTurn], min_piece_ms: i64) -> Vec<SpeakerChunk> {
    if len_ms <= 0 {
        return Vec::new();
    }
    let mut bounds: Vec<i64> = Vec::with_capacity(2 + 2 * turns.len());
    bounds.push(0);
    bounds.push(len_ms);
    for turn in turns {
        if turn.end_ms > turn.start_ms {
            for point in [turn.start_ms, turn.end_ms] {
                if point > 0 && point < len_ms {
                    bounds.push(point);
                }
            }
        }
    }
    bounds.sort_unstable();
    bounds.dedup();

    // Sweep instead of rescanning every turn per window: the bounds hold
    // every turn edge inside the clip, so a turn overlaps window [a, b]
    // exactly when it covers it (start <= a, end >= b). `active` keeps the
    // covering turns' indices in input order, which is the order
    // `speaker_for` breaks exact ties in. O(T log T + W·A), A the overlap
    // depth, instead of O(W·T).
    let mut by_start: Vec<usize> = (0..turns.len())
        .filter(|&index| turns[index].end_ms > turns[index].start_ms)
        .collect();
    by_start.sort_by_key(|&index| turns[index].start_ms);
    let mut next = 0;
    let mut active: Vec<usize> = Vec::new();
    let mut pieces: Vec<SpeakerChunk> = Vec::new();
    for span in bounds.windows(2) {
        while next < by_start.len() && turns[by_start[next]].start_ms <= span[0] {
            let index = by_start[next];
            let at = active.partition_point(|&other| other < index);
            active.insert(at, index);
            next += 1;
        }
        active.retain(|&index| turns[index].end_ms >= span[1]);
        let speaker = speaker_for_iter(span[0], span[1], active.iter().map(|&index| &turns[index]));
        match pieces.last_mut() {
            Some(piece) if piece.speaker == speaker => piece.end_ms = span[1],
            _ => pieces.push(SpeakerChunk {
                start_ms: span[0],
                end_ms: span[1],
                speaker,
            }),
        }
    }

    // A piece too short to stand on its own joins a neighbour, keeping the
    // neighbour's speaker: a blip is the neighbour's flicker more often than
    // its own turn. Merging only ever extends spans, so one pass settles it:
    // everything already kept is long enough, a short piece folds into the
    // last kept one, and a short head carries its start into the next piece
    // (a lone piece stays whatever its length).
    let count = pieces.len();
    let mut kept: Vec<SpeakerChunk> = Vec::with_capacity(count);
    let mut carry_start: Option<i64> = None;
    for (index, mut piece) in pieces.into_iter().enumerate() {
        if let Some(start) = carry_start.take() {
            piece.start_ms = start;
        }
        if piece.end_ms - piece.start_ms >= min_piece_ms {
            kept.push(piece);
        } else if let Some(previous) = kept.last_mut() {
            previous.end_ms = piece.end_ms;
        } else if index + 1 < count {
            carry_start = Some(piece.start_ms);
        } else {
            kept.push(piece);
        }
    }
    let mut pieces = kept;
    // Merging can make same-speaker pieces adjacent; `dedup_by` passes the
    // pair with `a` as the later element — the one it drops — so the earlier
    // `b` survives by taking the later's end.
    pieces.dedup_by(|a, b| {
        if a.speaker == b.speaker {
            b.end_ms = a.end_ms;
            true
        } else {
            false
        }
    });
    pieces
}

/// Where a cut at `at` slides to: the midpoint of the quietest 100 ms within
/// `radius` samples of it — the same search a long clip's chunk cuts use —
/// so a speaker cut lands in silence instead of mid-word.
fn snap_to_quiet(pcm: &[f32], at: usize, radius: usize) -> usize {
    if pcm.is_empty() {
        return 0;
    }
    let start = at.saturating_sub(radius).min(pcm.len() - 1);
    let end = (at + radius).min(pcm.len());
    if end <= start {
        return at.min(pcm.len());
    }
    start + quietest_span(&pcm[start..end], QUIET_SPAN_SAMPLES)
}

/// The sample ranges `pieces` cut `pcm` into: every internal boundary slides
/// into the quietest nearby span ([`snap_to_quiet`]) while the outer edges
/// stay at the clip's, so the ranges tile the clip without gaps or overlap
/// and each carries its piece. Degenerate inputs yield empty ranges.
fn piece_ranges(
    pcm: &[f32],
    pieces: &[SpeakerChunk],
) -> Vec<(std::ops::Range<usize>, SpeakerChunk)> {
    let mut ranges = Vec::with_capacity(pieces.len());
    let mut start = 0;
    for (index, piece) in pieces.iter().enumerate() {
        // The end of one piece is the start of the next: one snapped cut,
        // shared, so the pieces tile the clip without gaps or overlap.
        let end = if index + 1 < pieces.len() {
            let boundary = (piece.end_ms.max(0) as usize * 16).min(pcm.len());
            snap_to_quiet(pcm, boundary, SNAP_RADIUS_SAMPLES)
                .max(start + 1)
                .min(pcm.len())
        } else {
            pcm.len()
        };
        ranges.push((start..end, *piece));
        start = end;
    }
    ranges
}

/// Transcribes a clip piecewise, one piece per [`SpeakerChunk`]: the flow for
/// models without any timing, whose transcripts hold no rows to merge turns
/// into (see the module doc). The cut between two pieces slides into the
/// quietest nearby span, every piece is transcribed by `transcribe`, and each
/// non-empty piece becomes one speaker-attributed segment spanning the audio
/// actually transcribed; empty pieces are skipped. The text joins exactly as
/// an untimed run joins it, and `language` is the first piece's.
pub fn split_transcript(
    pcm: &[f32],
    turns: &[SpeakerTurn],
    mut transcribe: impl FnMut(&[f32]) -> Result<Transcript>,
) -> Result<Transcript> {
    let pieces = speaker_chunks(sample_offset_ms(pcm.len()), turns, MIN_PIECE_MS);
    let mut transcript = Transcript::default();
    for (range, piece) in piece_ranges(pcm, &pieces) {
        if range.is_empty() {
            continue;
        }
        let transcribed = transcribe(&pcm[range.start..range.end])?;
        let text = transcribed.text.trim();
        if !text.is_empty() {
            if transcript.language.is_none() {
                transcript.language = transcribed.language;
            }
            transcript.segments.push(TranscriptSegment {
                start_ms: sample_offset_ms(range.start),
                end_ms: sample_offset_ms(range.end),
                text: text.to_owned(),
                speaker: piece.speaker,
            });
        }
    }
    transcript.text = transcript
        .segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(transcript)
}

/// Re-splits only the transcript segments that straddle a diarize speaker
/// change: each straddling segment's span is partitioned by the turns
/// ([`speaker_chunks`]), the cuts slide into silence as
/// [`split_transcript`]'s do, and the pieces re-transcribe — a piece's own
/// rows (times moved onto the clip timeline, speaker stamped; a piece is
/// speaker-homogeneous by construction) replace the segment, with a span
/// row synthesized when the piece reports none. Segments holding one
/// speaker stay as the model produced them; a failed piece keeps its
/// segment whole; words inside a re-split span are replaced by the pieces'
/// own. Returns how many segments were re-split.
pub fn resplit_mixed_segments(
    pcm: &[f32],
    transcript: &mut Transcript,
    turns: &[SpeakerTurn],
    mut transcribe: impl FnMut(&[f32]) -> Result<Transcript>,
) -> usize {
    let mut resplit = 0;
    let mut segments = Vec::with_capacity(transcript.segments.len());
    let mut piece_words = Vec::new();
    let mut spans: Vec<(i64, i64)> = Vec::new();
    for (index, segment) in std::mem::take(&mut transcript.segments)
        .into_iter()
        .enumerate()
    {
        // Turns onto the segment's own timeline: a change at a segment edge
        // never lands inside it, so only true straddlers partition.
        // Only turns overlapping the segment can contribute (the rest add
        // no bound inside it and no overlap), so the per-segment work scales
        // with the turns near it, not the whole meeting's: O(S·T) filtering
        // instead of O(S·T²). Input order is kept, it breaks exact ties.
        let local: Vec<SpeakerTurn> = turns
            .iter()
            .filter(|turn| turn.end_ms > segment.start_ms && turn.start_ms < segment.end_ms)
            .map(|turn| SpeakerTurn {
                start_ms: turn.start_ms - segment.start_ms,
                end_ms: turn.end_ms - segment.start_ms,
                speaker: turn.speaker,
                p: turn.p,
            })
            .collect();
        let pieces = speaker_chunks(segment.end_ms - segment.start_ms, &local, MIN_PIECE_MS);
        let mut speakers: Vec<u32> = Vec::new();
        for piece in &pieces {
            if let Some(speaker) = piece.speaker
                && !speakers.contains(&speaker)
            {
                speakers.push(speaker);
            }
        }
        if speakers.len() < 2 {
            segments.push(segment);
            continue;
        }
        let mut rows: Vec<TranscriptSegment> = Vec::new();
        let mut failed = false;
        // Pieces push words as they go; a segment kept whole must take its
        // pieces' words back out, or they duplicate the model's own.
        let words_before = piece_words.len();
        let start = (segment.start_ms.max(0) as usize * 16).min(pcm.len());
        let end = (segment.end_ms.max(0) as usize * 16).min(pcm.len());
        if end > start {
            let span = &pcm[start..end];
            for (range, piece) in piece_ranges(span, &pieces) {
                if range.is_empty() {
                    continue;
                }
                match transcribe(&span[range.clone()]) {
                    Ok(transcribed) => {
                        let offset_ms = sample_offset_ms(start + range.start);
                        let text = transcribed.text.trim();
                        if !text.is_empty() && transcribed.segments.is_empty() {
                            rows.push(TranscriptSegment {
                                start_ms: offset_ms,
                                end_ms: sample_offset_ms(start + range.end),
                                text: text.to_owned(),
                                speaker: piece.speaker,
                            });
                        }
                        // A piece that reports its own rows keeps them, on
                        // the clip's timeline and under the piece's speaker.
                        for mut row in transcribed.segments {
                            if row.text.trim().is_empty() {
                                continue;
                            }
                            row.end_ms = row.end_ms.max(row.start_ms) + offset_ms;
                            row.start_ms += offset_ms;
                            row.speaker = piece.speaker;
                            rows.push(row);
                        }
                        for mut word in transcribed.words {
                            word.start_ms += offset_ms;
                            word.end_ms += offset_ms;
                            piece_words.push(word);
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            segment = index,
                            error = format!("{error:#}"),
                            "a piece of a mixed segment failed; keeping the model's segment"
                        );
                        failed = true;
                        break;
                    }
                }
            }
        }
        if failed || rows.is_empty() {
            piece_words.truncate(words_before);
            segments.push(segment);
            continue;
        }
        resplit += 1;
        spans.push((segment.start_ms, segment.end_ms));
        segments.extend(rows);
    }
    transcript.segments = segments;
    if resplit > 0 {
        // Words a re-split span owned are replaced by the pieces' own; words
        // outside every span keep their times. Time order keeps the merge
        // honest, and the text follows the rows it now has.
        for (start_ms, end_ms) in &spans {
            transcript
                .words
                // A word belongs to the span its midpoint falls in: model
                // word times overrun segment bounds by a few ms, and a
                // containment test would keep a straddler the pieces
                // transcribe again.
                .retain(|word| {
                    let mid = word.start_ms + (word.end_ms - word.start_ms) / 2;
                    !(mid >= *start_ms && mid < *end_ms)
                });
        }
        transcript.words.extend(piece_words);
        transcript.words.sort_by_key(|word| word.start_ms);
        transcript.text = transcript
            .segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
    }
    resplit
}

/// The speaker split for a stream, where the turns arrive after the words:
/// cuts a word-timed transcript's rows where the speaker changes and stamps
/// every resulting row with its speaker. Nothing is transcribed again — the
/// cut falls between words the model already timed — so the call never
/// touches the model, and a live stream keeps running meanwhile. The cuts
/// follow [`speaker_chunks`]: a flicker shorter than [`MIN_PIECE_MS`] merges
/// into its neighbour, and a pause between turns is not a cut (a word in it
/// belongs to whoever spoke before it). A row whose words do not spell out
/// its text, or a transcript without word times, keeps its rows and takes
/// [`assign_speakers`] instead.
pub fn resegment_by_speakers(transcript: &Transcript, turns: &[SpeakerTurn]) -> Transcript {
    let mut out = transcript.clone();
    if out.words.is_empty() {
        assign_speakers(&mut out, turns);
        return out;
    }
    if out.segments.is_empty() {
        // Words but no rows: one row over them all, to split.
        let start_ms = out
            .words
            .iter()
            .map(|word| word.start_ms)
            .min()
            .unwrap_or_default();
        let end_ms = out
            .words
            .iter()
            .map(|word| word.end_ms)
            .max()
            .unwrap_or_default();
        out.segments.push(TranscriptSegment {
            start_ms,
            end_ms,
            text: out.text.clone(),
            speaker: None,
        });
    }
    let midpoint = |word: &TranscriptSegment| (word.start_ms + word.end_ms) / 2;
    let mut rows = Vec::new();
    let mut next_word = 0;
    for segment in &out.segments {
        // Both lists run in time order: the words whose midpoint falls in
        // this row are the next run of them.
        let first = next_word;
        while next_word < out.words.len() && midpoint(&out.words[next_word]) < segment.end_ms {
            next_word += 1;
        }
        let mut start = first;
        while start < next_word && midpoint(&out.words[start]) < segment.start_ms {
            start += 1;
        }
        split_row(segment, &out.words[start..next_word], turns, &mut rows);
    }
    out.segments = rows;
    out
}

/// [`resegment_by_speakers`] for one row: kept whole with one speaker, or
/// cut between its words where [`speaker_chunks`] says the speaker changes.
fn split_row(
    row: &TranscriptSegment,
    words: &[TranscriptSegment],
    turns: &[SpeakerTurn],
    rows: &mut Vec<TranscriptSegment>,
) {
    // Turns onto the row's own timeline; only those overlapping it can cut.
    let local: Vec<SpeakerTurn> = turns
        .iter()
        .filter(|turn| turn.end_ms > row.start_ms && turn.start_ms < row.end_ms)
        .map(|turn| SpeakerTurn {
            start_ms: turn.start_ms - row.start_ms,
            end_ms: turn.end_ms - row.start_ms,
            speaker: turn.speaker,
            p: turn.p,
        })
        .collect();
    let pieces = speaker_chunks(row.end_ms - row.start_ms, &local, MIN_PIECE_MS);
    let whole = |speaker| TranscriptSegment {
        start_ms: row.start_ms,
        end_ms: row.end_ms,
        text: row.text.clone(),
        speaker,
    };
    if words.is_empty() || pieces.len() < 2 {
        // One speaker's row: as `assign_speakers` would stamp it, keeping
        // the model's own label where no turn reaches.
        let speaker = pieces
            .first()
            .and_then(|piece| piece.speaker)
            .or_else(|| speaker_for(row.start_ms, row.end_ms, turns))
            .or(row.speaker);
        rows.push(whole(speaker));
        return;
    }
    let Some(spans) = char_spans(&row.text, words.iter().map(|word| word.text.as_str())) else {
        // The words cannot be found in the text, so there is no clean place
        // to cut: the row stays whole under its dominant speaker.
        let speaker = speaker_for(row.start_ms, row.end_ms, turns).or(row.speaker);
        rows.push(whole(speaker));
        return;
    };
    let midpoint = |word: &TranscriptSegment| (word.start_ms + word.end_ms) / 2;
    // Who says each word: the piece its midpoint falls in. A word in a gap
    // between turns is not a change of speaker — a model's last token of a
    // sentence often runs on through the pause after it — so it takes the
    // speaker whose turn overlaps it most, else whoever spoke before the gap
    // (and a word ahead of the first turn, that turn's speaker).
    let speaker_of = |word: &TranscriptSegment| {
        let at = midpoint(word) - row.start_ms;
        pieces
            .iter()
            .find(|piece| at >= piece.start_ms && at < piece.end_ms)
            .and_then(|piece| piece.speaker)
            .or_else(|| speaker_for(word.start_ms, word.end_ms, turns))
    };
    let mut speakers: Vec<Option<u32>> = words.iter().map(speaker_of).collect();
    let mut before = None;
    for speaker in speakers.iter_mut() {
        if speaker.is_none() {
            *speaker = before;
        } else {
            before = *speaker;
        }
    }
    if let Some(first) = speakers.iter().flatten().next().copied() {
        for speaker in speakers.iter_mut().take_while(|speaker| speaker.is_none()) {
            *speaker = Some(first);
        }
    }
    // Runs of words one speaker says: (speaker, first word, last word).
    let mut runs: Vec<(Option<u32>, usize, usize)> = Vec::new();
    for (index, speaker) in speakers.into_iter().enumerate() {
        match runs.last_mut() {
            Some((last, _, end)) if *last == speaker => *end = index,
            _ => runs.push((speaker, index, index)),
        }
    }
    for (position, (speaker, first_word, last_word)) in runs.iter().enumerate() {
        // A run's text runs from its first word to the next run's first,
        // so every character of the row lands in exactly one run.
        let start = spans[*first_word].0;
        let end = runs
            .get(position + 1)
            .map_or(row.text.len(), |(_, next_word, _)| spans[*next_word].0);
        let text = row.text[start..end].trim();
        if text.is_empty() {
            continue;
        }
        rows.push(TranscriptSegment {
            start_ms: words[*first_word].start_ms,
            end_ms: words[*last_word].end_ms,
            text: text.to_owned(),
            speaker: speaker
                .or_else(|| speaker_for(row.start_ms, row.end_ms, turns))
                .or(row.speaker),
        });
    }
}

/// Where each of `parts` starts and ends in `text`, taking the parts in
/// order as the text's pieces with nothing but whitespace between them:
/// word by word, or token by token for a model whose "words" are sub-words.
/// `None` when `text` says something the parts do not spell out, so a
/// caller cannot trust a cut placed by them.
fn char_spans<'a>(
    text: &str,
    parts: impl ExactSizeIterator<Item = &'a str>,
) -> Option<Vec<(usize, usize)>> {
    let mut spans = Vec::with_capacity(parts.len());
    let mut cursor = 0;
    for part in parts {
        let part = part.trim();
        while let Some(blank) = text[cursor..].chars().next() {
            if !blank.is_whitespace() {
                break;
            }
            cursor += blank.len_utf8();
        }
        if !text[cursor..].starts_with(part) {
            return None;
        }
        spans.push((cursor, cursor + part.len()));
        cursor += part.len();
    }
    Some(spans)
}

/// How diarize turns reshape a transcript, beyond stamping each of the
/// model's own segments: the speaker-split enhancement. `Auto` (the
/// default) resolves against the loaded engine's model
/// ([`crate::Engine::speaker_split`], the runtime truth); the header-only
/// guess for before the load is [`speaker_split_for`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeakerSplit {
    #[default]
    Auto,
    /// Turns only stamp per-segment speakers — the merge without the
    /// enhancement.
    Off,
    /// The whole clip transcribes piecewise, one piece per speaker chunk
    /// ([`split_transcript`]): for models without any timing, whose
    /// transcripts hold one segment per clip however many people spoke.
    Pieces,
    /// The model's segments stay; only those straddling a speaker change
    /// re-transcribe piecewise ([`resplit_mixed_segments`]). Safe on models
    /// without timing too: their single whole-clip segment is a straddler
    /// whenever two speakers appear, so this degrades to [`Self::Pieces`].
    MixedSegments,
}

/// The speaker-split strategy a GGUF's header claims its family needs — the
/// pre-load guess beside [`crate::Engine::speaker_split`]'s runtime truth
/// (the same claim/truth split as [`crate::gguf_meta`]'s streaming flag and
/// `Engine::streams`). Families whose transcribe-cpp capabilities report no
/// timestamp kind answer [`SpeakerSplit::Pieces`]; everything timed or
/// unknown answers [`SpeakerSplit::MixedSegments`], which degrades
/// gracefully on the timing-less.
pub fn speaker_split_for(meta: &GgufMeta) -> SpeakerSplit {
    match meta.architecture.as_str() {
        // transcribe-cpp 0.4.1 family invariants: max_timestamp_kind = NONE
        // (each arch's capabilities.cpp; names as the arch registry has
        // them — the module dirs "cohere"/"granite_nar" register as
        // "cohere_asr"/"granite_speech_nar").
        "canary"
        | "canary_qwen"
        | "cohere_asr"
        | "funasr_nano"
        | "granite_speech5_ctc"
        | "granite_speech_nar"
        | "moonshine"
        | "moonshine_streaming"
        | "qwen3_asr"
        | "sensevoice"
        | "voxtral"
        | "voxtral_realtime" => SpeakerSplit::Pieces,
        // whisper (segment timings), parakeet (token), and families this
        // build has not met: err toward keeping the model's own rows and
        // still split a straddler.
        _ => SpeakerSplit::MixedSegments,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::TranscriptSegment;

    fn turn(start_ms: i64, end_ms: i64, speaker: u32) -> SpeakerTurn {
        SpeakerTurn {
            start_ms,
            end_ms,
            speaker,
            p: 1.0,
        }
    }

    fn segments(spans: &[(i64, i64)]) -> Vec<TranscriptSegment> {
        spans
            .iter()
            .map(|&(start_ms, end_ms)| TranscriptSegment {
                start_ms,
                end_ms,
                text: String::new(),
                speaker: None,
            })
            .collect()
    }

    /// 旧实现(逐窗口全量扫 turn、逐个找短片合并),作为扫描线版本的对照。
    fn speaker_chunks_reference(
        len_ms: i64,
        turns: &[SpeakerTurn],
        min_piece_ms: i64,
    ) -> Vec<SpeakerChunk> {
        if len_ms <= 0 {
            return Vec::new();
        }
        let mut bounds = vec![0, len_ms];
        for turn in turns {
            if turn.end_ms > turn.start_ms {
                for point in [turn.start_ms, turn.end_ms] {
                    if point > 0 && point < len_ms {
                        bounds.push(point);
                    }
                }
            }
        }
        bounds.sort_unstable();
        bounds.dedup();
        let mut pieces: Vec<SpeakerChunk> = Vec::new();
        for span in bounds.windows(2) {
            let speaker = speaker_for(span[0], span[1], turns);
            match pieces.last_mut() {
                Some(piece) if piece.speaker == speaker => piece.end_ms = span[1],
                _ => pieces.push(SpeakerChunk {
                    start_ms: span[0],
                    end_ms: span[1],
                    speaker,
                }),
            }
        }
        while pieces.len() > 1 {
            let Some(index) = (0..pieces.len())
                .find(|&index| pieces[index].end_ms - pieces[index].start_ms < min_piece_ms)
            else {
                break;
            };
            if index > 0 {
                let end = pieces[index].end_ms;
                pieces.remove(index);
                pieces[index - 1].end_ms = end;
            } else {
                let start = pieces[0].start_ms;
                pieces.remove(0);
                pieces[0].start_ms = start;
            }
        }
        pieces.dedup_by(|a, b| {
            if a.speaker == b.speaker {
                b.end_ms = a.end_ms;
                true
            } else {
                false
            }
        });
        pieces
    }

    /// 扫描线 + 单遍合并必须与旧实现逐位一致:随机 turn(含越界、退化、
    /// 重叠、同 p 平手、NaN p)上对拍。
    #[test]
    fn speaker_chunks_matches_the_reference_on_random_turns() {
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move |modulo: i64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % modulo as u64) as i64
        };
        for case in 0..2_000 {
            let len_ms = 1 + next(20_000);
            let count = next(40) as usize;
            let turns: Vec<SpeakerTurn> = (0..count)
                .map(|_| {
                    let start = next(len_ms + 2_000) - 1_000;
                    SpeakerTurn {
                        start_ms: start,
                        end_ms: start + next(4_000) - 200,
                        speaker: next(4) as u32,
                        p: match next(5) {
                            0 => f32::NAN,
                            1 => 0.5,
                            _ => next(100) as f32 / 100.0,
                        },
                    }
                })
                .collect();
            let min_piece = [0, 1, 600, 5_000][case % 4];
            assert_eq!(
                speaker_chunks(len_ms, &turns, min_piece),
                speaker_chunks_reference(len_ms, &turns, min_piece),
                "case {case}: len {len_ms}, min {min_piece}, turns {turns:?}"
            );
        }
    }

    /// 只把与段重叠的 turn 投到段内,结果与全量投影一致。
    #[test]
    fn segment_local_turns_match_the_full_projection() {
        let turns = [
            turn(-500, 200, 1),
            turn(0, 1_200, 2),
            turn(1_000, 2_600, 1),
            turn(2_600, 4_000, 3),
            turn(9_000, 9_500, 2),
        ];
        for (start, end) in [(0, 2_000), (900, 2_700), (2_600, 4_000), (5_000, 6_000)] {
            let shift = |list: &mut dyn Iterator<Item = &SpeakerTurn>| -> Vec<SpeakerTurn> {
                list.map(|turn| SpeakerTurn {
                    start_ms: turn.start_ms - start,
                    end_ms: turn.end_ms - start,
                    ..*turn
                })
                .collect()
            };
            let full = shift(&mut turns.iter());
            let local = shift(
                &mut turns
                    .iter()
                    .filter(|turn| turn.end_ms > start && turn.start_ms < end),
            );
            assert_eq!(
                speaker_chunks(end - start, &full, MIN_PIECE_MS),
                speaker_chunks(end - start, &local, MIN_PIECE_MS),
                "segment {start}-{end}"
            );
        }
    }

    /// NaN p 视为 0,不能压过真实概率赢下平手。
    #[test]
    fn a_nan_probability_never_wins_a_tie() {
        let mut real = turn(0, 500, 1);
        real.p = 0.1;
        let mut unset = turn(500, 1_000, 2);
        unset.p = f32::NAN;
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &[unset, real]);
        assert_eq!(transcript.segments[0].speaker, Some(1));
    }

    /// 无重叠 turn 时保留模型自带的 speaker。
    #[test]
    fn a_segment_without_turns_keeps_the_models_speaker() {
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000)]),
            ..Transcript::default()
        };
        transcript.segments[0].speaker = Some(7);
        assign_speakers(&mut transcript, &[turn(5_000, 6_000, 1)]);
        assert_eq!(transcript.segments[0].speaker, Some(7));
    }

    /// 每段取重叠时长最大的 speaker;平手按 p 加权;无重叠为 None。
    #[test]
    fn the_longest_overlap_wins_and_ties_go_to_probability() {
        // 段 0-1000:说话人 1 重叠 900,说话人 2 重叠 500 → 1。
        // 段 1500-2500:只有说话人 2 → 2。
        let turns = [turn(0, 900, 1), turn(700, 2500, 2)];
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000), (1_500, 2_500)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &turns);
        assert_eq!(transcript.segments[0].speaker, Some(1));
        assert_eq!(transcript.segments[1].speaker, Some(2));
    }

    #[test]
    fn an_exact_overlap_tie_goes_to_the_larger_p() {
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000)]),
            ..Transcript::default()
        };
        let mut loud = turn(0, 600, 1);
        loud.p = 0.9;
        let mut quiet = turn(400, 1_000, 2);
        quiet.p = 0.2;
        assign_speakers(&mut transcript, &[loud, quiet]);
        assert_eq!(transcript.segments[0].speaker, Some(1));
        assign_speakers(&mut transcript, &[quiet, loud]);
        assert_eq!(transcript.segments[0].speaker, Some(1), "与顺序无关");
    }

    #[test]
    fn a_segment_no_turn_touches_has_no_speaker() {
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000), (2_000, 3_000)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &[turn(2_100, 2_900, 1)]);
        assert_eq!(transcript.segments[0].speaker, None);
        assert_eq!(transcript.segments[1].speaker, Some(1));
    }

    #[test]
    fn one_turn_per_speaker_overlaps_sum_before_the_winner_is_picked() {
        // 说话人 1 两段各重叠 300(合计 600),说话人 2 一段重叠 500 → 1。
        let turns = [turn(0, 300, 1), turn(700, 1_000, 1), turn(300, 800, 2)];
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &turns);
        assert_eq!(transcript.segments[0].speaker, Some(1));
    }

    #[test]
    fn a_single_speaker_labels_every_segment_it_overlaps() {
        let turns = [turn(0, 4_000, 3)];
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000), (1_000, 2_000), (3_500, 4_500)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &turns);
        assert!(
            transcript.segments[..2]
                .iter()
                .all(|segment| segment.speaker == Some(3))
        );
        assert_eq!(transcript.segments[2].speaker, Some(3), "重叠 500ms 也归属");
    }

    #[test]
    fn degenerate_turns_and_spans_never_panic_or_win() {
        // 起点在终点之后的 turn、零长段:都不贡献归属。
        let turns = [turn(2_000, 1_000, 1), turn(0, 1_000, 2)];
        let mut transcript = Transcript {
            segments: segments(&[(1_500, 1_500), (0, 1_000)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &turns);
        assert_eq!(transcript.segments[0].speaker, None);
        assert_eq!(transcript.segments[1].speaker, Some(2));
    }

    #[test]
    fn empty_turns_leave_every_segment_unattributed() {
        let mut transcript = Transcript {
            segments: segments(&[(0, 1_000)]),
            ..Transcript::default()
        };
        assign_speakers(&mut transcript, &[]);
        assert_eq!(transcript.segments[0].speaker, None);
    }

    fn chunk(start_ms: i64, end_ms: i64, speaker: Option<u32>) -> SpeakerChunk {
        SpeakerChunk {
            start_ms,
            end_ms,
            speaker,
        }
    }

    /// 交替的两个说话人切成两片;重叠交接段两边全覆盖 → `speaker_for`
    /// 平手(`max_by` 取后注册者)归第二个说话人。
    #[test]
    fn alternating_speakers_cut_into_two_pieces() {
        let turns = [turn(0, 2_000, 1), turn(2_000, 4_000, 2)];
        assert_eq!(
            speaker_chunks(4_000, &turns, 600),
            vec![chunk(0, 2_000, Some(1)), chunk(2_000, 4_000, Some(2))]
        );
        let overlapping = [turn(0, 2_400, 1), turn(1_400, 4_000, 2)];
        assert_eq!(
            speaker_chunks(4_000, &overlapping, 600),
            vec![chunk(0, 1_400, Some(1)), chunk(1_400, 4_000, Some(2))]
        );
    }

    /// 短于 min 的翻转/空隙并入前片,同说话人相邻段合并且整段归一个人。
    #[test]
    fn short_flickers_and_gaps_merge_into_the_previous_piece() {
        let turns = [
            turn(0, 2_000, 1),
            turn(2_100, 2_500, 2), // 400ms 翻转
            turn(2_600, 4_000, 1),
        ];
        let pieces = speaker_chunks(4_000, &turns, 600);
        assert_eq!(pieces, vec![chunk(0, 4_000, Some(1))]);
    }

    /// 短头部(无前片)并入后一片,保留后片的说话人。
    #[test]
    fn a_short_head_merges_into_the_next_piece() {
        let turns = [turn(0, 300, 1), turn(300, 4_000, 2)];
        let pieces = speaker_chunks(4_000, &turns, 600);
        assert_eq!(pieces, vec![chunk(0, 4_000, Some(2))]);
    }

    /// 长(≥min)无归属空隙自成一 None 片,不被吞并。
    #[test]
    fn a_long_unattributed_gap_stands_on_its_own() {
        let turns = [turn(0, 1_000, 1), turn(2_000, 3_000, 2)];
        let pieces = speaker_chunks(3_000, &turns, 600);
        assert_eq!(
            pieces,
            vec![
                chunk(0, 1_000, Some(1)),
                chunk(1_000, 2_000, None),
                chunk(2_000, 3_000, Some(2))
            ]
        );
    }

    /// 空 turns / 退化 turns / 非正长度:安全返回。
    #[test]
    fn degenerate_inputs_return_whole_or_nothing() {
        assert_eq!(speaker_chunks(0, &[turn(0, 100, 1)], 600), Vec::new());
        assert_eq!(speaker_chunks(1_000, &[], 600), vec![chunk(0, 1_000, None)]);
        assert_eq!(
            speaker_chunks(1_000, &[turn(2_000, 1_000, 1)], 600),
            vec![chunk(0, 1_000, None)]
        );
    }

    /// 越界 turns 被 clamp,不产生 0 长或越界片(段内部分 ≥ min 才立得住)。
    #[test]
    fn turns_outside_the_clip_are_clamped_away() {
        let turns = [turn(-500, 900, 1), turn(1_200, 5_000, 2)];
        assert_eq!(
            speaker_chunks(2_000, &turns, 600),
            vec![chunk(0, 1_200, Some(1)), chunk(1_200, 2_000, Some(2))]
        );
    }

    /// 切点滑进 ±radius 内最静的 100ms 窗中心。
    #[test]
    fn a_cut_slides_into_the_quietest_nearby_span() {
        // 3s 音频:整体有声,1.0s–1.1s(16000–17600 样本)是静音。
        let mut pcm = vec![0.5; 48_000];
        pcm[16_000..17_600].fill(0.0);
        let cut = snap_to_quiet(&pcm, 16_800, 4_000);
        assert_eq!(cut, 16_800, "静音窗中心即切点");
        // 均匀能量(处处同响)时平手取最靠后的窗:窗口 [28000,36000) 的
        // 最后一个 1600 窗起点 34400,中心 35200。
        let flat = vec![0.3; 48_000];
        assert_eq!(snap_to_quiet(&flat, 32_000, 4_000), 35_200);
        assert_eq!(snap_to_quiet(&[], 100, 4_000), 0);
    }

    /// 分片转写:两片各成一段、自带说话人;文本按片拼接。
    #[test]
    fn split_transcript_attributes_each_piece() {
        let turns = [turn(0, 2_000, 1), turn(2_000, 4_000, 2)];
        let pcm = vec![0.3; 64_000]; // 4s
        let transcript = split_transcript(&pcm, &turns, |piece| {
            Ok(Transcript {
                text: format!("len{}", piece.len()),
                language: Some("en".to_string()),
                ..Transcript::default()
            })
        })
        .expect("分片转写成功");
        assert_eq!(transcript.text, "len35200 len28800");
        assert_eq!(
            transcript
                .segments
                .iter()
                .map(|segment| (segment.start_ms, segment.end_ms, segment.speaker))
                .collect::<Vec<_>>(),
            vec![(0, 2_200, Some(1)), (2_200, 4_000, Some(2))],
            "切点滑动后段界 = 实际音频边界(35200 样本 = 2200ms)"
        );
        assert_eq!(transcript.language, Some("en".to_string()));
    }

    /// 空文本片被跳过,不产生空段;语言取第一个非空片。
    #[test]
    fn empty_pieces_are_skipped() {
        let turns = [turn(0, 2_000, 1), turn(2_000, 4_000, 2)];
        let pcm = vec![0.3; 64_000];
        let transcript = split_transcript(&pcm, &turns, |piece| {
            let empty = piece.len() > 30_000; // 第一片 35200 → 空;第二片 28800 → 有声
            Ok(Transcript {
                text: if empty {
                    String::new()
                } else {
                    "spoken".to_string()
                },
                language: (!empty).then(|| "en".to_string()),
                ..Transcript::default()
            })
        })
        .expect("分片转写成功");
        assert_eq!(transcript.segments.len(), 1);
        assert_eq!(transcript.segments[0].speaker, Some(2));
        assert_eq!(transcript.language, Some("en".to_string()));
    }

    /// 任一片转写失败:整体 Err(引擎侧降级整段归并)。
    #[test]
    fn a_failing_piece_fails_the_whole_split() {
        let turns = [turn(0, 2_000, 1), turn(2_000, 4_000, 2)];
        let pcm = vec![0.3; 64_000];
        let error = split_transcript(&pcm, &turns, |_| Err(eyre::eyre!("piece failed")))
            .expect_err("失败必须传播");
        assert!(format!("{error:#}").contains("piece failed"));
    }

    /// 跨换人点的段被替换为逐片行(平移回段轴、钉片 speaker);干净段、
    /// 区域外 words 原样保留。
    #[test]
    fn resplit_replaces_only_straddling_segments() {
        let turns = [turn(0, 2_600, 1), turn(2_600, 4_000, 2)];
        let pcm = vec![0.3; 64_000]; // 4s
        let mut transcript = Transcript {
            text: "clean mixed".to_string(),
            language: Some("en".to_string()),
            segments: segments(&[(0, 2_000), (2_000, 4_000)]),
            words: segments(&[(100, 200), (2_500, 2_600)]),
        };
        transcript.segments[0].text = "clean".into();
        transcript.segments[1].text = "mixed".into();
        transcript.words[0].text = "a".into();
        transcript.words[1].text = "b".into();
        // 引擎流程:归并先给每段盖 speaker 章,重切在其后
        assign_speakers(&mut transcript, &turns);
        let resplit = resplit_mixed_segments(&pcm, &mut transcript, &turns, |piece| {
            Ok(Transcript {
                text: format!("t{}", piece.len()),
                ..Transcript::default()
            })
        });
        assert_eq!(resplit, 1, "只有第二段跨了 2600ms 的换人点");
        assert_eq!(
            transcript
                .segments
                .iter()
                .map(|segment| {
                    (
                        segment.start_ms,
                        segment.end_ms,
                        segment.text.as_str(),
                        segment.speaker,
                    )
                })
                .collect::<Vec<_>>(),
            vec![
                (0, 2_000, "clean", Some(1)),
                // 段内片界 600ms 吸附到 800ms(平手取最靠后的静窗)
                (2_000, 2_800, "t12800", Some(1)),
                (2_800, 4_000, "t19200", Some(2)),
            ]
        );
        // 重切区域内的 word 被丢弃(片转写没给),区域外保留;text 重建
        assert_eq!(
            transcript
                .words
                .iter()
                .map(|word| (word.start_ms, word.end_ms, word.text.as_str()))
                .collect::<Vec<_>>(),
            vec![(100, 200, "a")]
        );
        assert_eq!(transcript.text, "clean t12800 t19200");
        assert_eq!(transcript.language, Some("en".to_string()), "语言不被触碰");
    }

    /// 换人点恰好落在段边界:两段都不混合,转写闭包一次都不该被调。
    #[test]
    fn a_change_at_a_segment_edge_does_not_resplit() {
        let turns = [turn(0, 2_000, 1), turn(2_000, 4_000, 2)];
        let pcm = vec![0.3; 64_000];
        let mut transcript = Transcript {
            text: "a b".to_string(),
            language: None,
            segments: segments(&[(0, 2_000), (2_000, 4_000)]),
            words: Vec::new(),
        };
        let before = transcript.clone();
        let resplit = resplit_mixed_segments(&pcm, &mut transcript, &turns, |piece| {
            panic!("no piece should transcribe (got {} samples)", piece.len())
        });
        assert_eq!(resplit, 0);
        assert_eq!(transcript, before, "零重切 = transcript 逐字节原样");
    }

    /// 某片失败只保住那一段(逐段降级),其它混合段照常重切。
    #[test]
    fn a_failing_piece_keeps_its_segment_whole() {
        // 两个混合段:0–4000(2000 换人)与 4000–7000(5500 换人),
        // 片长各异(35200/28800 与 27200/20800),只让第一段首片失败
        let turns = [
            turn(0, 2_000, 1),
            turn(2_000, 4_000, 2),
            turn(4_000, 5_500, 1),
            turn(5_500, 7_000, 2),
        ];
        let pcm = vec![0.3; 112_000]; // 7s
        let mut transcript = Transcript {
            text: "one two".to_string(),
            language: None,
            segments: segments(&[(0, 4_000), (4_000, 7_000)]),
            words: Vec::new(),
        };
        transcript.segments[0].text = "one".into();
        transcript.segments[1].text = "two".into();
        let resplit = resplit_mixed_segments(&pcm, &mut transcript, &turns, |piece| {
            if piece.len() == 35_200 {
                Err(eyre::eyre!("boom"))
            } else {
                Ok(Transcript {
                    text: format!("t{}", piece.len()),
                    ..Transcript::default()
                })
            }
        });
        assert_eq!(resplit, 1, "第一段保原样,第二段重切成功");
        assert_eq!(
            transcript
                .segments
                .iter()
                .map(|segment| (segment.text.as_str(), segment.speaker))
                .collect::<Vec<_>>(),
            vec![("one", None), ("t27200", Some(1)), ("t20800", Some(2))]
        );
    }

    /// 片转写自带 segments/words 时优先采用(平移 + 钉 speaker),合成行
    /// 只在片没有自己的行时兜底。
    #[test]
    fn piece_rows_prefer_the_pieces_own_rows() {
        let turns = [turn(0, 2_000, 1), turn(2_000, 4_000, 2)];
        let pcm = vec![0.3; 64_000];
        let mut transcript = Transcript {
            text: "mixed".to_string(),
            language: None,
            segments: segments(&[(0, 4_000)]),
            words: Vec::new(),
        };
        transcript.segments[0].text = "mixed".into();
        let resplit = resplit_mixed_segments(&pcm, &mut transcript, &turns, |_| {
            Ok(Transcript {
                text: "ignored".to_string(),
                language: None,
                segments: vec![TranscriptSegment {
                    start_ms: 0,
                    end_ms: 300,
                    text: "own".into(),
                    speaker: None,
                }],
                words: vec![TranscriptSegment {
                    start_ms: 50,
                    end_ms: 150,
                    text: "w".into(),
                    speaker: None,
                }],
            })
        });
        assert_eq!(resplit, 1);
        // 换人点 2000ms 吸附到 2200ms:两片各带自己的行,时间平移、
        // speaker 钉片的主人
        assert_eq!(
            transcript
                .segments
                .iter()
                .map(|segment| (segment.start_ms, segment.end_ms, segment.speaker))
                .collect::<Vec<_>>(),
            vec![(0, 300, Some(1)), (2_200, 2_500, Some(2))]
        );
        assert_eq!(
            transcript
                .words
                .iter()
                .map(|word| (word.start_ms, word.end_ms))
                .collect::<Vec<_>>(),
            vec![(50, 150), (2_250, 2_350)]
        );
    }

    /// meta 快方法:已知无时间戳家族 → Pieces;有时间戳与未知 →
    /// MixedSegments(对无时间戳模型优雅退化,安全默认)。
    #[test]
    fn speaker_split_for_maps_families() {
        let meta = |architecture: &str| GgufMeta {
            architecture: architecture.to_string(),
            streaming: false,
            name: None,
        };
        assert_eq!(speaker_split_for(&meta("qwen3_asr")), SpeakerSplit::Pieces);
        assert_eq!(speaker_split_for(&meta("cohere_asr")), SpeakerSplit::Pieces);
        assert_eq!(
            speaker_split_for(&meta("granite_speech5_ctc")),
            SpeakerSplit::Pieces
        );
        assert_eq!(
            speaker_split_for(&meta("whisper")),
            SpeakerSplit::MixedSegments
        );
        assert_eq!(
            speaker_split_for(&meta("parakeet")),
            SpeakerSplit::MixedSegments
        );
        assert_eq!(
            speaker_split_for(&meta("made_up")),
            SpeakerSplit::MixedSegments,
            "未知家族走安全默认"
        );
    }

    // ── resegment_by_speakers:词级时间戳按换人点切行,不碰模型 ──

    fn word(start_ms: i64, end_ms: i64, text: &str) -> TranscriptSegment {
        TranscriptSegment {
            start_ms,
            end_ms,
            text: text.into(),
            speaker: None,
        }
    }

    /// 一行覆盖整段,文本就是词按序拼接
    fn word_timed(start_ms: i64, end_ms: i64, words: Vec<TranscriptSegment>) -> Transcript {
        let text = words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Transcript {
            text: text.clone(),
            language: None,
            segments: vec![TranscriptSegment {
                start_ms,
                end_ms,
                text,
                speaker: None,
            }],
            words,
        }
    }

    fn rows(transcript: &Transcript) -> Vec<(i64, i64, &str, Option<u32>)> {
        transcript
            .segments
            .iter()
            .map(|segment| {
                (
                    segment.start_ms,
                    segment.end_ms,
                    segment.text.as_str(),
                    segment.speaker,
                )
            })
            .collect()
    }

    #[test]
    fn a_word_timed_row_cuts_where_the_speaker_changes() {
        let transcript = word_timed(
            0,
            1_400,
            vec![
                word(0, 300, "Hello"),
                word(300, 600, "there."),
                word(700, 800, "How"),
                word(800, 1_100, "are"),
                word(1_100, 1_400, "you."),
            ],
        );
        let out = resegment_by_speakers(&transcript, &[turn(0, 650, 1), turn(650, 1_400, 2)]);
        assert_eq!(out.text, "Hello there. How are you.", "整体文本不变");
        assert_eq!(out.words, transcript.words, "词不动");
        assert_eq!(
            rows(&out),
            [
                (0, 600, "Hello there.", Some(1)),
                (700, 1_400, "How are you.", Some(2))
            ],
            "在换人点两侧的词之间切开,标点留在原词上"
        );
    }

    #[test]
    fn a_flicker_shorter_than_a_piece_does_not_cut() {
        let transcript = word_timed(
            0,
            2_500,
            vec![
                word(0, 500, "one"),
                word(500, 1_000, "two"),
                word(1_000, 1_300, "three"),
                word(1_300, 2_000, "four"),
                word(2_000, 2_500, "five"),
            ],
        );
        let out = resegment_by_speakers(
            &transcript,
            &[
                turn(0, 1_000, 1),
                turn(1_000, 1_300, 2),
                turn(1_300, 2_500, 1),
            ],
        );
        assert_eq!(
            rows(&out),
            [(0, 2_500, "one two three four five", Some(1))],
            "300ms 的翻转并回邻居,整行一个人"
        );
    }

    #[test]
    fn sub_word_tokens_cut_as_cleanly_as_words() {
        let transcript = word_timed(
            0,
            2_000,
            vec![
                word(0, 500, "in"),
                word(500, 1_000, "tern"),
                word(1_000, 1_500, "ational"),
                word(1_500, 2_000, "ly"),
            ],
        );
        // 词间没有空格:文本是子词直接拼接
        let mut transcript = transcript;
        transcript.segments[0].text = "internationally".into();
        transcript.text = "internationally".into();
        let out = resegment_by_speakers(&transcript, &[turn(0, 1_000, 1), turn(1_000, 2_000, 2)]);
        assert_eq!(
            rows(&out),
            [
                (0, 1_000, "intern", Some(1)),
                (1_000, 2_000, "ationally", Some(2))
            ]
        );
    }

    #[test]
    fn words_that_do_not_spell_the_text_keep_the_row_whole() {
        let transcript = word_timed(
            0,
            2_000,
            vec![word(0, 1_000, "Hello"), word(1_000, 2_000, "there")],
        );
        let mut transcript = transcript;
        transcript.segments[0].text = "Hi".into();
        let out = resegment_by_speakers(&transcript, &[turn(0, 1_200, 1), turn(1_200, 2_000, 2)]);
        assert_eq!(
            rows(&out),
            [(0, 2_000, "Hi", Some(1))],
            "找不到词在文本里的位置就不切,整行归重叠最大的说话人"
        );
    }

    #[test]
    fn without_word_times_the_rows_only_take_speakers() {
        let mut transcript = word_timed(0, 1_000, vec![word(0, 1_000, "Hello")]);
        transcript.words.clear();
        transcript.segments.push(TranscriptSegment {
            start_ms: 1_000,
            end_ms: 2_000,
            text: "there".into(),
            speaker: None,
        });
        transcript.text = "Hello there".into();
        let out = resegment_by_speakers(&transcript, &[turn(0, 1_000, 1), turn(1_000, 2_000, 2)]);
        assert_eq!(
            rows(&out),
            [
                (0, 1_000, "Hello", Some(1)),
                (1_000, 2_000, "there", Some(2))
            ]
        );
    }

    #[test]
    fn words_without_a_row_get_one_to_split() {
        let mut transcript = word_timed(
            0,
            2_000,
            vec![word(0, 1_000, "one"), word(1_000, 2_000, "two")],
        );
        transcript.segments.clear();
        let out = resegment_by_speakers(&transcript, &[turn(0, 1_000, 1), turn(1_000, 2_000, 2)]);
        assert_eq!(
            rows(&out),
            [(0, 1_000, "one", Some(1)), (1_000, 2_000, "two", Some(2))]
        );
    }

    #[test]
    fn a_word_past_the_last_turn_takes_the_speaker_before_it() {
        let transcript = word_timed(
            0,
            2_400,
            vec![word(0, 1_200, "one"), word(1_200, 2_400, "two")],
        );
        let out = resegment_by_speakers(&transcript, &[turn(0, 1_200, 1)]);
        assert_eq!(
            rows(&out),
            [(0, 2_400, "one two", Some(1))],
            "turn 之后的停顿不是换人:停顿里的词归前面那个说话人"
        );
    }

    /// parakeet 的样子:句尾带标点的 token 一直延伸到后面的停顿里,中点
    /// 落在两条 turn 之间;同一个人接着说,再换另一个人。
    #[test]
    fn words_in_a_pause_between_turns_are_not_a_cut() {
        let transcript = word_timed(
            0,
            6_000,
            vec![
                word(0, 1_000, "Hello"),
                word(1_000, 3_000, "there."),
                word(3_500, 4_000, "How"),
                word(4_000, 4_500, "are"),
                word(4_500, 5_500, "you."),
            ],
        );
        let out = resegment_by_speakers(&transcript, &[turn(0, 2_000, 1), turn(3_400, 6_000, 2)]);
        assert_eq!(
            rows(&out),
            [
                (0, 3_000, "Hello there.", Some(1)),
                (3_500, 5_500, "How are you.", Some(2))
            ],
            "只在换人处切;延伸进停顿的 \"there.\" 仍归说话人 1"
        );
    }

    #[test]
    fn a_word_wholly_in_a_pause_joins_who_spoke_before_it() {
        let transcript = word_timed(
            0,
            6_000,
            vec![
                word(0, 1_000, "Hello"),
                word(2_400, 2_900, "hmm"),
                word(3_500, 4_000, "How"),
            ],
        );
        let out = resegment_by_speakers(&transcript, &[turn(0, 2_000, 1), turn(3_400, 6_000, 2)]);
        assert_eq!(
            rows(&out),
            [
                (0, 2_900, "Hello hmm", Some(1)),
                (3_500, 4_000, "How", Some(2))
            ]
        );
    }

    #[test]
    fn a_word_ahead_of_the_first_turn_takes_its_speaker() {
        let transcript = word_timed(
            0,
            2_000,
            vec![word(0, 900, "Hey"), word(1_100, 1_500, "there")],
        );
        let out = resegment_by_speakers(&transcript, &[turn(1_000, 2_000, 1)]);
        assert_eq!(
            rows(&out),
            [(0, 1_500, "Hey there", Some(1))],
            "turn 开始之前(diarize 的反应延迟)的词归这个说话人"
        );
    }

    #[test]
    fn char_spans_follow_the_parts_or_give_up() {
        let parts = ["a", "b"];
        assert_eq!(
            char_spans("a b", parts.iter().copied()),
            Some(vec![(0, 1), (2, 3)])
        );
        assert_eq!(
            char_spans(" ab", parts.iter().copied()),
            Some(vec![(1, 2), (2, 3)])
        );
        assert_eq!(char_spans("a c", parts.iter().copied()), None);
        assert_eq!(char_spans("ba", parts.iter().copied()), None);
        let none: Vec<&str> = Vec::new();
        assert_eq!(char_spans("anything", none.iter().copied()), Some(vec![]));
    }
}
