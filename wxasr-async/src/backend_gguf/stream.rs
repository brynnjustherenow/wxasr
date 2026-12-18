//! Streaming diarization for the gguf backend: the commits of a session
//! whose diarizer runs next to its ASR, on a thread of its own.
//!
//! A diarize stream trails the audio by about a second (the low-latency
//! look-ahead), so when a rotation closes a segment its speakers are not
//! final yet. The session neither waits nor commits blind. The closed
//! segment goes into a queue and its text stays on the partial plate, in
//! front of the next segment's text. Once the diarizer's water mark passes
//! the segment's end the segment is stamped and cut out of the partial as
//! the `Commit`, and the partial shrinks to the next segment's text. The
//! event order stays `(Partial* Commit)*`, every Commit carries final
//! speakers, and nothing is ever revised.
//!
//! What a queued segment holds depends on what the ASR model can say about
//! its words ([`Plan`]). A model with word timings is transcribed when the
//! segment closes and cut between words when the turns are final — nothing
//! is transcribed again, so the ASR model is free for the next segment's
//! stream throughout. A model with only segment timings is transcribed when
//! the segment closes too, and the rows that straddle a speaker change are
//! re-cut afterwards. A model without timings says nothing about where its
//! words are, so its text depends on the cuts and is transcribed piece by
//! piece once the turns are final.
//!
//! The engine runs one live stream at a time, and a job of any other kind
//! interrupts it. So the transcription at a rotation runs between two
//! streams, and the plans that finish a segment on the engine once the turns
//! are final (`Rows`, `Pieces`) only stream where the session has no live
//! stream of its own for them to interrupt. The same goes for the offline
//! fallback once the stream has died ([`StreamCommit::stamps_on_the_engine`]).

use std::any::Any;
use std::collections::VecDeque;
use std::sync::Arc;

use gguf_asr::diarize::{assign_speakers, resegment_by_speakers};
use gguf_asr::{
    SpeakerSplit, SpeakerTurn, StreamState, StreamingDiarizer, TimestampLevel, Transcript,
};

/// How much audio one feed of the diarize thread carries at least: 200 ms.
/// Each feed returns every turn since the stream began, so a feed per
/// captured block would copy the whole list 50 times a second for nothing.
const FEED_SAMPLES: usize = 3_200;

/// Where a session's diarize turns come from: the streaming diarizer, or a
/// script in the tests.
pub(super) trait TurnSource: Send + Any {
    /// Takes 16 kHz mono audio in order, from the session's first sample.
    fn push(&mut self, pcm: &[f32]);
    /// The session time (ms) through which the turns are final; `None`
    /// until the diarizer has produced anything.
    fn processed_ms(&self) -> Option<i64>;
    /// Every turn since the session began, as of the latest feed.
    fn turns(&self) -> Arc<Vec<SpeakerTurn>>;
    /// Why the stream died, once it did.
    fn failure(&self) -> Option<String>;
    /// Ends the stream and answers with the final turns.
    fn flush(&mut self) -> Result<Arc<Vec<SpeakerTurn>>, String>;
}

/// The real source: a [`StreamingDiarizer`] fed in blocks.
pub(super) struct Batched {
    diarizer: StreamingDiarizer,
    held: Vec<f32>,
}

impl Batched {
    pub(super) fn new(diarizer: StreamingDiarizer) -> Self {
        Self {
            diarizer,
            held: Vec::with_capacity(FEED_SAMPLES),
        }
    }
}

impl TurnSource for Batched {
    fn push(&mut self, pcm: &[f32]) {
        self.held.extend_from_slice(pcm);
        if self.held.len() >= FEED_SAMPLES {
            let block = std::mem::take(&mut self.held);
            self.diarizer.feed(&block);
        }
    }

    fn processed_ms(&self) -> Option<i64> {
        matches!(
            self.diarizer.state(),
            StreamState::Live | StreamState::Flushed
        )
        .then(|| self.diarizer.processed_ms())
    }

    fn turns(&self) -> Arc<Vec<SpeakerTurn>> {
        self.diarizer.turns()
    }

    fn failure(&self) -> Option<String> {
        self.diarizer.failure()
    }

    fn flush(&mut self) -> Result<Arc<Vec<SpeakerTurn>>, String> {
        if !self.held.is_empty() {
            let block = std::mem::take(&mut self.held);
            self.diarizer.feed(&block);
        }
        self.diarizer.flush().map_err(|error| format!("{error:#}"))
    }
}

/// How a queued segment gets its speakers once the diarizer has caught up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// Word timings: transcribed when it closed, cut between its words when
    /// the turns are final. Nothing is transcribed again.
    Words,
    /// Segment timings only: transcribed when it closed; the rows that
    /// straddle a speaker change are re-cut by transcribing their pieces.
    Rows,
    /// No timings: the text depends on the cuts, so the whole segment is
    /// transcribed piece by piece once the turns are final.
    Pieces,
    /// The split is off: transcribed when it closed, a speaker per row.
    Off,
}

impl Plan {
    /// The plan for a backend's `split` setting on a model whose finest
    /// timings are `timestamps`. `Auto` is resolved by the engine before it
    /// gets here; met anyway, it reads as `MixedSegments`.
    pub(super) fn for_model(split: SpeakerSplit, timestamps: TimestampLevel) -> Self {
        match (split, timestamps) {
            (SpeakerSplit::Off, _) => Plan::Off,
            (_, TimestampLevel::None) | (SpeakerSplit::Pieces, _) => Plan::Pieces,
            (SpeakerSplit::MixedSegments | SpeakerSplit::Auto, TimestampLevel::Word) => Plan::Words,
            (SpeakerSplit::MixedSegments | SpeakerSplit::Auto, _) => Plan::Rows,
        }
    }

    /// Whether finishing a queued segment runs a job on the ASR engine
    /// (`Rows` re-cuts rows, `Pieces` transcribes pieces) rather than
    /// working on text alone. An engine job interrupts a live stream of the
    /// same engine, so these cannot stream next to a stream of the
    /// session's own.
    pub(super) fn stamps_on_the_engine(self) -> bool {
        matches!(self, Plan::Rows | Plan::Pieces)
    }
}

/// Transcribes a clip with the model's timings, without speakers.
pub(super) type TimedTranscriber = Box<dyn FnMut(&[f32]) -> Option<Transcript> + Send>;
/// Transcribes a clip under its final turns: `Pieces` splits the whole
/// clip, `Rows` re-cuts an already timed transcript.
pub(super) type TurnTranscriber =
    Box<dyn FnMut(&[f32], Option<Transcript>, &[SpeakerTurn]) -> Option<Transcript> + Send>;
/// Diarizes a clip offline: what is left once the stream has died.
pub(super) type OfflineTurns = Box<dyn FnMut(&[f32]) -> Option<Vec<SpeakerTurn>> + Send>;

/// A closed segment, waiting for the diarizer to pass its end.
struct PendingSegment {
    /// Where the segment sits on the session's timeline.
    start_ms: i64,
    end_ms: i64,
    /// Its audio: what `Pieces` cuts and what the fallback diarizes.
    pcm: Vec<f32>,
    /// Its timed transcript, for the plans that transcribe at the rotation.
    timed: Option<Transcript>,
    /// What it says so far: the partial plate shows it until the commit.
    shown: String,
    /// Whether any speech was heard: a silent segment waits for nothing.
    speech: bool,
}

/// A session's streaming diarize side: the turn source, the plan, and the
/// queue of closed segments whose speakers are not final yet. The session
/// feeds it audio and rotations, reads [`Self::prefix`] for every partial it
/// emits, and takes a transcript from [`Self::commit_ready`] whenever there
/// is one to emit as a `Commit`.
pub(super) struct StreamCommit {
    source: Box<dyn TurnSource>,
    plan: Plan,
    timed: TimedTranscriber,
    with_turns: TurnTranscriber,
    fallback: OfflineTurns,
    pending: VecDeque<PendingSegment>,
    /// Set once the stream died, with the reason: from then on nothing is
    /// waited for and every segment takes the offline turns.
    dead: Option<String>,
}

impl StreamCommit {
    pub(super) fn new(
        source: Box<dyn TurnSource>,
        plan: Plan,
        timed: TimedTranscriber,
        with_turns: TurnTranscriber,
        fallback: OfflineTurns,
    ) -> Self {
        Self {
            source,
            plan,
            timed,
            with_turns,
            fallback,
            pending: VecDeque::new(),
            dead: None,
        }
    }

    /// The session's audio, in order.
    pub(super) fn push(&mut self, pcm: &[f32]) {
        self.source.push(pcm);
    }

    /// A rotation closed the segment `[start_ms, end_ms)` of the session:
    /// `pcm` its audio and `shown` what it said so far. The plans that can
    /// transcribe it now do; its commit waits for the water mark.
    pub(super) fn rotate(
        &mut self,
        start_ms: i64,
        end_ms: i64,
        pcm: Vec<f32>,
        shown: String,
        speech: bool,
    ) {
        tracing::debug!(
            start_ms,
            end_ms,
            speech,
            "a rotation queued its segment for the streaming diarize"
        );
        let timed = match self.plan {
            Plan::Words | Plan::Rows | Plan::Off => (self.timed)(&pcm),
            Plan::Pieces => None,
        };
        self.pending.push_back(PendingSegment {
            start_ms,
            end_ms,
            pcm,
            timed,
            shown,
            speech,
        });
    }

    /// What the closed, uncommitted segments say: the front of every
    /// partial until they commit.
    pub(super) fn prefix(&self) -> String {
        self.pending
            .iter()
            .map(|segment| segment.shown.trim())
            .filter(|shown| !shown.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Notes a diarize stream that died. Call it before asking whether
    /// [`Self::commit_ready`] may run: once the stream is dead every segment
    /// is finished on the engine, which a live stream of the session's own
    /// must not be interrupted for.
    pub(super) fn poll(&mut self) {
        if let Some(reason) = self.source.failure() {
            self.die(reason);
        }
    }

    /// Whether the next segment [`Self::commit_ready`] takes would be
    /// finished on the ASR engine: the plans that re-cut or transcribe, and
    /// every plan once the stream died.
    pub(super) fn stamps_on_the_engine(&self) -> bool {
        self.plan.stamps_on_the_engine() || self.dead.is_some()
    }

    /// The oldest queued segment as its `Commit`, on the session's timeline,
    /// once the diarizer has passed its end; `None` while it has not, or
    /// when nothing is queued. A dead stream commits at once with the
    /// offline turns.
    pub(super) fn commit_ready(&mut self) -> Option<Transcript> {
        self.poll();
        let ready = self.dead.is_some()
            || self.pending.front().is_some_and(|segment| {
                !segment.speech
                    || self
                        .source
                        .processed_ms()
                        .is_some_and(|processed_ms| processed_ms >= segment.end_ms)
            });
        if !ready {
            return None;
        }
        self.pending.pop_front().map(|segment| self.stamp(segment))
    }

    /// Ends the diarize stream and commits everything still queued, oldest
    /// first, with the final turns.
    pub(super) fn finish(&mut self) -> Vec<Transcript> {
        if self.dead.is_none()
            && let Err(reason) = self.source.flush()
        {
            self.die(reason);
        }
        std::mem::take(&mut self.pending)
            .into_iter()
            .map(|segment| self.stamp(segment))
            .collect()
    }

    fn die(&mut self, reason: String) {
        if self.dead.is_none() {
            tracing::warn!(
                %reason,
                "the streaming diarizer died; the rest of this session takes the offline diarize"
            );
            self.dead = Some(reason);
        }
    }

    /// Stamps one queued segment with the turns of its span and moves it
    /// onto the session's timeline.
    fn stamp(&mut self, segment: PendingSegment) -> Transcript {
        let PendingSegment {
            start_ms,
            end_ms,
            pcm,
            timed,
            shown,
            speech,
        } = segment;
        // Nothing was said: nothing to stamp, nothing to transcribe.
        if !speech {
            return Transcript::default();
        }
        let turns: Vec<SpeakerTurn> = if self.dead.is_some() {
            (self.fallback)(&pcm).unwrap_or_default()
        } else {
            self.source
                .turns()
                .iter()
                .filter(|turn| turn.end_ms > start_ms && turn.start_ms < end_ms)
                .map(|turn| SpeakerTurn {
                    start_ms: turn.start_ms - start_ms,
                    end_ms: turn.end_ms - start_ms,
                    speaker: turn.speaker,
                    p: turn.p,
                })
                .collect()
        };
        let mut transcript = match (self.plan, timed) {
            (Plan::Pieces, _) => (self.with_turns)(&pcm, None, &turns),
            (Plan::Rows, Some(timed)) => {
                // A re-cut that fails still leaves the transcript it was
                // going to improve: stamped, uncut.
                let uncut = timed.clone();
                (self.with_turns)(&pcm, Some(timed), &turns).or_else(|| {
                    let mut transcript = uncut;
                    assign_speakers(&mut transcript, &turns);
                    Some(transcript)
                })
            }
            (_, Some(timed)) => Some(match self.plan {
                Plan::Words => resegment_by_speakers(&timed, &turns),
                _ => {
                    let mut transcript = timed;
                    assign_speakers(&mut transcript, &turns);
                    transcript
                }
            }),
            (_, None) => None,
        }
        .unwrap_or_else(|| Transcript {
            text: shown,
            ..Transcript::default()
        });
        offset(&mut transcript, start_ms);
        transcript
    }
}

/// Times relative to a segment onto the session's timeline.
fn offset(transcript: &mut Transcript, offset_ms: i64) {
    for span in transcript
        .segments
        .iter_mut()
        .chain(transcript.words.iter_mut())
    {
        span.start_ms += offset_ms;
        span.end_ms += offset_ms;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_asr::TranscriptSegment;
    use std::sync::Mutex;

    fn turn(start_ms: i64, end_ms: i64, speaker: u32) -> SpeakerTurn {
        SpeakerTurn {
            start_ms,
            end_ms,
            speaker,
            p: 1.0,
        }
    }

    fn word(start_ms: i64, end_ms: i64, text: &str) -> TranscriptSegment {
        TranscriptSegment {
            start_ms,
            end_ms,
            text: text.into(),
            speaker: None,
        }
    }

    /// A diarizer on a script, which the test keeps a hand on.
    #[derive(Default)]
    struct Script {
        processed_ms: Option<i64>,
        turns: Vec<SpeakerTurn>,
        failure: Option<String>,
        flushed: bool,
    }

    struct Scripted(Arc<Mutex<Script>>);

    impl Scripted {
        /// The source, and the script it reads.
        fn on_script() -> (Box<Self>, Arc<Mutex<Script>>) {
            let script = Arc::new(Mutex::new(Script::default()));
            (Box::new(Self(script.clone())), script)
        }
    }

    impl TurnSource for Scripted {
        fn push(&mut self, _pcm: &[f32]) {}

        fn processed_ms(&self) -> Option<i64> {
            self.0.lock().unwrap().processed_ms
        }

        fn turns(&self) -> Arc<Vec<SpeakerTurn>> {
            Arc::new(self.0.lock().unwrap().turns.clone())
        }

        fn failure(&self) -> Option<String> {
            self.0.lock().unwrap().failure.clone()
        }

        fn flush(&mut self) -> Result<Arc<Vec<SpeakerTurn>>, String> {
            let mut script = self.0.lock().unwrap();
            script.flushed = true;
            script.processed_ms = Some(i64::MAX);
            if let Some(reason) = &script.failure {
                return Err(reason.clone());
            }
            Ok(Arc::new(script.turns.clone()))
        }
    }

    /// What a `StreamCommit` did to the model: every call's clip length.
    #[derive(Default)]
    struct Calls {
        timed: Vec<usize>,
        with_turns: Vec<(usize, bool, usize)>,
        fallback: Vec<usize>,
    }

    fn commit(plan: Plan, source: Box<dyn TurnSource>, calls: Arc<Mutex<Calls>>) -> StreamCommit {
        let timed: TimedTranscriber = {
            let calls = calls.clone();
            Box::new(move |pcm| {
                calls.lock().unwrap().timed.push(pcm.len());
                // One word-timed row over the clip, a word per second.
                let words: Vec<_> = (0..pcm.len() / 16_000)
                    .map(|second| word(second as i64 * 1_000, (second as i64 + 1) * 1_000, "w"))
                    .collect();
                let text = "w ".repeat(words.len()).trim_end().to_owned();
                Some(Transcript {
                    text: text.clone(),
                    language: None,
                    segments: vec![TranscriptSegment {
                        start_ms: 0,
                        end_ms: (pcm.len() / 16) as i64,
                        text,
                        speaker: None,
                    }],
                    words,
                })
            })
        };
        let with_turns: TurnTranscriber = {
            let calls = calls.clone();
            Box::new(move |pcm, timed, turns| {
                calls
                    .lock()
                    .unwrap()
                    .with_turns
                    .push((pcm.len(), timed.is_some(), turns.len()));
                let mut transcript = timed.unwrap_or_default();
                transcript.text = format!("split/{}", transcript.text.trim());
                transcript.segments = vec![TranscriptSegment {
                    start_ms: 0,
                    end_ms: (pcm.len() / 16) as i64,
                    text: String::new(),
                    speaker: turns.first().map(|turn| turn.speaker),
                }];
                Some(transcript)
            })
        };
        let fallback: OfflineTurns = {
            let calls = calls.clone();
            Box::new(move |pcm| {
                calls.lock().unwrap().fallback.push(pcm.len());
                Some(vec![turn(0, (pcm.len() / 16) as i64, 9)])
            })
        };
        StreamCommit::new(source, plan, timed, with_turns, fallback)
    }

    /// Queues the speech `[from_ms, to_ms)` of the session as a rotation
    /// would.
    fn rotate(commit: &mut StreamCommit, from_ms: i64, to_ms: i64, text: &str) {
        commit.rotate(
            from_ms,
            to_ms,
            vec![0.1; ((to_ms - from_ms) * 16) as usize],
            text.to_owned(),
            true,
        );
    }

    #[test]
    fn a_closed_segment_waits_for_the_water_mark() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        let mut commit = commit(Plan::Words, source, calls.clone());
        rotate(&mut commit, 0, 2_000, "one");
        assert_eq!(
            commit.prefix(),
            "one",
            "the closed segment stays on the plate"
        );
        assert!(commit.commit_ready().is_none(), "nothing is final yet");

        script.lock().unwrap().processed_ms = Some(1_999);
        assert!(
            commit.commit_ready().is_none(),
            "a millisecond short is still short"
        );

        script.lock().unwrap().processed_ms = Some(2_000);
        let transcript = commit
            .commit_ready()
            .expect("the water mark passed the end");
        assert_eq!(transcript.segments[0].start_ms, 0);
        assert_eq!(
            transcript.segments[0].end_ms, 2_000,
            "on the session's timeline"
        );
        assert_eq!(commit.prefix(), "", "and off the plate");
        assert!(commit.commit_ready().is_none(), "nothing else is queued");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.timed, [32_000], "transcribed once, at the rotation");
        assert!(
            calls.with_turns.is_empty(),
            "word timings cut without the model"
        );
    }

    #[test]
    fn a_silent_segment_commits_at_once() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, _) = Scripted::on_script();
        let mut commit = commit(Plan::Pieces, source, calls.clone());
        commit.rotate(0, 1_000, vec![0.0; 16_000], String::new(), false);
        let transcript = commit.commit_ready().expect("nothing to wait for");
        assert!(transcript.text.is_empty() && transcript.segments.is_empty());
        assert!(
            calls.lock().unwrap().with_turns.is_empty(),
            "nothing said, nothing transcribed"
        );
    }

    #[test]
    fn word_timed_rows_are_cut_between_words_by_the_final_turns() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().processed_ms = Some(5_000);
        script.lock().unwrap().turns = vec![turn(1_000, 3_400, 1), turn(3_400, 5_000, 2)];
        let mut commit = commit(Plan::Words, source, calls);
        rotate(&mut commit, 1_000, 5_000, "w w w w");
        let transcript = commit.commit_ready().unwrap();
        let rows: Vec<(i64, i64, &str, Option<u32>)> = transcript
            .segments
            .iter()
            .map(|row| (row.start_ms, row.end_ms, row.text.as_str(), row.speaker))
            .collect();
        assert_eq!(
            rows,
            [
                (1_000, 3_000, "w w", Some(1)),
                (3_000, 5_000, "w w", Some(2))
            ],
            "the turns are read on the segment's own span and the rows moved to the session's"
        );
        assert_eq!(
            transcript.text, "w w w w",
            "the text is what was timed at the rotation"
        );
    }

    #[test]
    fn segment_timed_rows_are_recut_by_the_engine_once_the_turns_are_final() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().processed_ms = Some(3_000);
        script.lock().unwrap().turns = vec![turn(500, 2_000, 1), turn(2_000, 3_000, 2)];
        let mut commit = commit(Plan::Rows, source, calls.clone());
        rotate(&mut commit, 0, 3_000, "a b");
        let transcript = commit.commit_ready().unwrap();
        assert_eq!(
            transcript.text, "split/w w w",
            "the timed transcript went back in"
        );
        assert_eq!(transcript.segments[0].speaker, Some(1));
        assert_eq!(
            calls.lock().unwrap().with_turns,
            [(48_000, true, 2)],
            "one re-cut, with the timed transcript and the segment's turns"
        );
    }

    #[test]
    fn untimed_segments_are_transcribed_with_the_final_turns() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().processed_ms = Some(3_000);
        let mut commit = commit(Plan::Pieces, source, calls.clone());
        rotate(&mut commit, 0, 3_000, "so far");
        assert_eq!(commit.prefix(), "so far");
        let transcript = commit.commit_ready().unwrap();
        assert_eq!(transcript.text, "split/", "text only comes with the turns");
        let calls = calls.lock().unwrap();
        assert!(calls.timed.is_empty(), "nothing to time at the rotation");
        assert_eq!(calls.with_turns, [(48_000, false, 0)]);
    }

    #[test]
    fn segments_commit_oldest_first() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().processed_ms = Some(2_000);
        let mut commit = commit(Plan::Off, source, calls);
        rotate(&mut commit, 0, 2_000, "one");
        rotate(&mut commit, 2_000, 4_000, "two");
        assert_eq!(commit.prefix(), "one two");
        let first = commit.commit_ready().unwrap();
        assert_eq!(first.segments[0].start_ms, 0, "the older one first");
        assert_eq!(commit.prefix(), "two", "the newer one stays on the plate");
        assert!(
            commit.commit_ready().is_none(),
            "its water mark has not passed"
        );
    }

    #[test]
    fn a_dead_stream_falls_back_to_the_offline_turns() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().failure = Some("the diarize stream failed".into());
        let mut commit = commit(Plan::Off, source, calls.clone());
        rotate(&mut commit, 0, 2_000, "one");
        let transcript = commit
            .commit_ready()
            .expect("a dead stream waits for nothing");
        assert_eq!(
            transcript.segments[0].speaker,
            Some(9),
            "the offline diarize answered"
        );
        rotate(&mut commit, 2_000, 4_000, "two");
        let second = commit.commit_ready().expect("still dead, still at once");
        assert_eq!(second.segments[0].speaker, Some(9));
        assert_eq!(
            calls.lock().unwrap().fallback,
            [32_000, 32_000],
            "and it answers for every segment after"
        );
    }

    #[test]
    fn finish_commits_everything_with_the_final_turns() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().processed_ms = Some(1_000);
        script.lock().unwrap().turns = vec![turn(0, 4_000, 3)];
        let mut commit = commit(Plan::Off, source, calls);
        rotate(&mut commit, 0, 2_000, "one");
        rotate(&mut commit, 2_000, 4_000, "two");
        let transcripts = commit.finish();
        assert_eq!(
            transcripts.len(),
            2,
            "both queued segments, without waiting"
        );
        assert_eq!(
            transcripts
                .iter()
                .map(|transcript| transcript.segments[0].speaker)
                .collect::<Vec<_>>(),
            [Some(3), Some(3)],
            "stamped with what the flush answered"
        );
        assert!(script.lock().unwrap().flushed);
        assert_eq!(commit.prefix(), "", "nothing stays queued");
    }

    #[test]
    fn the_plan_follows_the_split_and_the_timings() {
        assert_eq!(
            Plan::for_model(SpeakerSplit::Auto, TimestampLevel::Word),
            Plan::Words
        );
        assert_eq!(
            Plan::for_model(SpeakerSplit::MixedSegments, TimestampLevel::Word),
            Plan::Words
        );
        assert_eq!(
            Plan::for_model(SpeakerSplit::MixedSegments, TimestampLevel::Segment),
            Plan::Rows
        );
        assert_eq!(
            Plan::for_model(SpeakerSplit::Pieces, TimestampLevel::Word),
            Plan::Pieces
        );
        assert_eq!(
            Plan::for_model(SpeakerSplit::MixedSegments, TimestampLevel::None),
            Plan::Pieces
        );
        assert_eq!(
            Plan::for_model(SpeakerSplit::Off, TimestampLevel::Segment),
            Plan::Off
        );
        // Cutting between timed words and stamping rows work on text alone;
        // re-cutting rows and transcribing pieces run on the engine.
        assert!(Plan::Rows.stamps_on_the_engine() && Plan::Pieces.stamps_on_the_engine());
        assert!(!Plan::Words.stamps_on_the_engine() && !Plan::Off.stamps_on_the_engine());
    }

    #[test]
    fn a_failed_recut_keeps_the_timed_transcript() {
        let (source, script) = Scripted::on_script();
        script.lock().unwrap().processed_ms = Some(3_000);
        script.lock().unwrap().turns = vec![turn(0, 3_000, 2)];
        let timed = |pcm: &[f32]| {
            Some(Transcript {
                text: "timed".into(),
                language: None,
                segments: vec![TranscriptSegment {
                    start_ms: 0,
                    end_ms: (pcm.len() / 16) as i64,
                    text: "timed".into(),
                    speaker: None,
                }],
                words: Vec::new(),
            })
        };
        let mut commit = StreamCommit::new(
            source,
            Plan::Rows,
            Box::new(timed),
            // The re-cut fails.
            Box::new(|_, _, _| None),
            Box::new(|_| None),
        );
        rotate(&mut commit, 0, 3_000, "on the plate");
        let transcript = commit.commit_ready().unwrap();
        assert_eq!(
            transcript.text, "timed",
            "the transcript timed at the rotation, not the text on the plate"
        );
        assert_eq!(
            transcript.segments[0].speaker,
            Some(2),
            "stamped all the same, uncut"
        );
    }

    #[test]
    fn a_dead_stream_is_known_before_anything_is_taken_off_the_queue() {
        let calls = Arc::new(Mutex::new(Calls::default()));
        let (source, script) = Scripted::on_script();
        let mut commit = commit(Plan::Words, source, calls);
        assert!(
            !commit.stamps_on_the_engine(),
            "word timings cut on text alone"
        );
        rotate(&mut commit, 0, 2_000, "one");
        script.lock().unwrap().failure = Some("the diarize stream failed".into());
        assert!(!commit.stamps_on_the_engine(), "not looked yet");
        commit.poll();
        assert!(
            commit.stamps_on_the_engine(),
            "from now on every segment takes the offline diarize, on the engine"
        );
        assert_eq!(
            commit.prefix(),
            "one",
            "looking takes nothing off the queue"
        );
    }

    // ── PseudoSession 接上流式 diarize:事件序与 Partial 内容 ─────

    mod session {
        use std::sync::Arc;

        use crate::preprocess::InputConverter;

        use super::super::super::{
            AsrEvent, AsrEvents, AsrSession, AudioIn, PseudoSession, RotateCtx, RotatePolicy,
            SegmentTranscriber, SilenceSource, Transcript,
        };
        use super::*;

        struct Sink(Vec<AsrEvent>);

        impl AsrEvents for Sink {
            fn emit(&mut self, event: AsrEvent) -> bool {
                self.0.push(event);
                true
            }
        }

        /// 440Hz 中等音量:能量门判为语音
        fn speech_ms(ms: u32) -> Vec<i16> {
            (0..ms as usize * 16)
                .map(|i| {
                    (3000.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 16000.0).sin())
                        as i16
                })
                .collect()
        }

        fn contents(events: &[AsrEvent]) -> Vec<&str> {
            events
                .iter()
                .map(|event| match event {
                    AsrEvent::Partial(text) | AsrEvent::Commit(text) | AsrEvent::End(text) => {
                        text.content.as_str()
                    }
                })
                .collect()
        }

        fn kinds(events: &[AsrEvent]) -> Vec<&'static str> {
            events
                .iter()
                .map(|event| match event {
                    AsrEvent::Partial(_) => "P",
                    AsrEvent::Commit(_) => "C",
                    AsrEvent::End(_) => "E",
                })
                .collect()
        }

        /// 轮换后旧段留在 Partial 的前缀里,diarize 追上才切出 Commit;
        /// 事件序 `(Partial* Commit)* End`。
        #[test]
        fn a_closed_segment_stays_on_the_partial_until_its_speakers_are_final() {
            let (source, script) = Scripted::on_script();
            script.lock().unwrap().turns = vec![turn(0, 2_000, 1), turn(2_000, 10_000, 2)];
            let calls = Arc::new(Mutex::new(Calls::default()));
            let commit = commit(Plan::Pieces, source, calls);
            let transcribe: SegmentTranscriber = Box::new(|segment: &[f32], _| {
                Some(Transcript {
                    text: format!("{}ms", segment.len() / 16),
                    ..Transcript::default()
                })
            });
            let rotate = RotatePolicy::Custom(Arc::new(|ctx: &RotateCtx| ctx.stream_ms >= 2_000));
            let mut session = PseudoSession::with_transcriber(
                transcribe,
                InputConverter::new(AudioIn::MONO_16K).expect("16k mono 直通"),
                SilenceSource::default(),
                None,
                Some(commit),
                rotate,
                true,
                500,
            );
            let mut sink = Sink(Vec::new());
            session.push(&vec![0_i16; 3_200], &mut sink); // 200ms 前导
            for _ in 0..25 {
                session.push(&speech_ms(100), &mut sink); // 到 2.7s
            }
            assert_eq!(
                kinds(&sink.0),
                ["P", "P", "P", "P"],
                "2s 处轮换了,但 diarize 还没追上:没有 Commit"
            );
            assert_eq!(
                contents(&sink.0),
                ["500ms", "1000ms", "1500ms", "1500ms 500ms"],
                "轮换后旧段文本留在板子上,新段文本接在后面"
            );

            script.lock().unwrap().processed_ms = Some(2_000);
            session.push(&speech_ms(100), &mut sink);
            assert_eq!(kinds(&sink.0), ["P", "P", "P", "P", "C", "P"]);
            assert_eq!(
                contents(&sink.0)[4..],
                ["split/", "500ms"],
                "Commit 之后板子只剩新段"
            );
            let AsrEvent::Commit(committed) = &sink.0[4] else {
                panic!("the fifth event is the commit");
            };
            assert_eq!(committed.segments[0].start_ms, 0);
            assert_eq!(committed.segments[0].end_ms, 2_000, "会话时间轴");
            assert_eq!(
                committed.segments[0].speaker,
                Some(1),
                "终局 turn 上的说话人"
            );

            session.finish(&mut sink);
            assert_eq!(kinds(&sink.0), ["P", "P", "P", "P", "C", "P", "E"]);
            let AsrEvent::End(ended) = &sink.0[6] else {
                panic!("the last event is the end");
            };
            assert_eq!(
                (ended.segments[0].start_ms, ended.segments[0].end_ms),
                (2_000, 2_800)
            );
            assert_eq!(ended.segments[0].speaker, Some(2));
        }
    }
}
