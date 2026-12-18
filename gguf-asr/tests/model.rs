//! Model-file tests, gated on `GGUFASR_MODEL` (a path to a GGUF speech
//! model). Every test here skips silently when the variable is unset, so
//! `cargo test` needs no model:
//!
//! ```text
//! GGUFASR_MODEL=path/to/model.gguf cargo test -p gguf-asr --test model
//! ```
//!
//! The model loads **once per process** and every test shares the same
//! `Arc<Engine>` — five tests are not five 845 MB loads. `GGUFASR_LANG`
//! (an ISO code; for models that cannot auto-detect) and `GGUFASR_DEVICE`
//! (`auto` the default, `gpu`, or `cpu`) are read at that first load.
//! `auto` prefers a healthy GPU (Vulkan) and falls back to the CPU on its
//! own, so the same suite covers both paths: run it once with no override
//! for the GPU path and once with `GGUFASR_DEVICE=cpu` for the CPU path.

use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use gguf_asr::{Device, Engine, ModelSpec, SessionEvent, SessionEvents, StreamingSession};

fn model_path() -> Option<String> {
    std::env::var("GGUFASR_MODEL")
        .ok()
        .filter(|path| !path.is_empty())
}

/// The standalone diarize model, `GGUFASR_DIARIZE_MODEL` (a path to a
/// Sortformer GGUF). `None` = the shared engine loads without diarization
/// and the diarize tests skip.
fn diarize_path() -> Option<String> {
    std::env::var("GGUFASR_DIARIZE_MODEL")
        .ok()
        .filter(|path| !path.is_empty())
}

/// The device the shared engine loads on, from `GGUFASR_DEVICE`
/// (`auto`|`gpu`|`cpu`, default `auto`).
fn device_choice() -> Device {
    match std::env::var("GGUFASR_DEVICE").ok().as_deref() {
        Some("gpu") => Device::Gpu,
        Some("cpu") => Device::Cpu,
        Some("auto") | None => Device::Auto,
        Some(other) => panic!("GGUFASR_DEVICE must be auto, gpu, or cpu, not {other}"),
    }
}

/// The spec a path loads with: parakeet needs its `en` hint plus the 400 ms
/// trailing silence; other models take the `GGUFASR_LANG` hint or auto-detect.
fn spec_for(path: &str) -> ModelSpec {
    if path.to_ascii_lowercase().contains("parakeet") {
        ModelSpec::unified_english(path)
    } else {
        match std::env::var("GGUFASR_LANG")
            .ok()
            .filter(|lang| !lang.is_empty())
        {
            Some(lang) => ModelSpec {
                language: Some(lang),
                ..ModelSpec::new(path)
            },
            None => ModelSpec::new(path),
        }
    }
}

/// The model file loaded once per process, shared by every test here.
/// `None` when `GGUFASR_MODEL` is unset (the caller skips). With
/// `GGUFASR_DIARIZE_MODEL` set the same load carries the diarize model; unset,
/// the load path is byte-for-byte the old one.
fn shared_engine() -> Option<Arc<Engine>> {
    static ENGINE: OnceLock<Option<Arc<Engine>>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let path = model_path()?;
            let spec = spec_for(&path);
            let diarize = diarize_path();
            let device = device_choice();
            let started = Instant::now();
            let engine = Arc::new(
                Engine::load_with_diarize(
                    &spec,
                    device,
                    diarize.as_deref().map(std::path::Path::new),
                )
                .unwrap_or_else(|error| panic!("could not load {}: {error:#}", path)),
            );
            println!(
                "loaded model={path} diarize={:?} device={device:?} load_ms={}",
                diarize.as_deref().unwrap_or("-"),
                started.elapsed().as_millis(),
            );
            Some(engine)
        })
        .clone()
}

/// The loaded engine, or skip the test (no `GGUFASR_MODEL`).
macro_rules! engine_or_skip {
    () => {
        match shared_engine() {
            Some(engine) => engine,
            None => return,
        }
    };
}

/// Records everything a session emits, mirroring how a unified-layer sink
/// would behave (this is the whole adapter a wxasr-async backend needs).
#[derive(Default)]
struct Collector {
    events: Vec<SessionEvent>,
}

impl SessionEvents for Collector {
    fn emit(&mut self, event: SessionEvent) -> bool {
        self.events.push(event);
        true
    }
}

/// `gguf_meta` reads only the file header (no weights): the model's own
/// claims about streaming. parakeet advertises `stt.capability.streaming`
/// (its C++ family default never sets it — the KV is the only source);
/// whisper/qwen have no such KV. This test never touches the engine, so
/// it is fast even with `GGUFASR_MODEL` set.
#[test]
fn gguf_meta_reads_the_models_own_header() {
    let Some(path) = model_path() else {
        return;
    };
    let meta = gguf_asr::gguf_meta(&path)
        .unwrap_or_else(|error| panic!("could not read the header of {path}: {error:#}"));
    println!(
        "arch={} streaming={} name={:?}",
        meta.architecture, meta.streaming, meta.name
    );
    assert!(!meta.architecture.is_empty());
    let lower = path.to_ascii_lowercase();
    if lower.contains("parakeet") {
        assert!(meta.streaming, "parakeet advertises streaming");
    } else if lower.contains("whisper") || lower.contains("qwen") {
        assert!(!meta.streaming, "whisper/qwen have no streaming KV");
    }
}

#[test]
fn a_streaming_session_maps_onto_the_push_contract() {
    let engine = engine_or_skip!();
    let mut session = StreamingSession::open(engine, true);
    let mut out = Collector::default();
    // 1.5 s of silence in arbitrary i16 chunks: partials may come or not
    // (silence), but the clip accumulates whatever the chunk sizes are.
    for _ in 0..15 {
        session.push(&[0_i16; 1600], &mut out);
    }
    assert_eq!(session.pushed_samples(), 24_000);
    // One finish: exactly one Final (or none for empty text), then done.
    session.finish(&mut out);
    session.finish(&mut out);
    let finals = out
        .events
        .iter()
        .filter(|event| matches!(event, SessionEvent::Final(_)))
        .count();
    assert!(
        finals <= 1,
        "a session finalizes at most once: {:?}",
        out.events
    );
    assert_eq!(
        out.events
            .iter()
            .filter(|event| matches!(event, SessionEvent::Partial(_)))
            .count(),
        out.events.len() - finals
    );
}

#[test]
fn loads_and_transcribes_a_clip_offline() {
    let engine = engine_or_skip!();
    let transcribed = engine
        .transcribe_clip(vec![0.0; 24_000])
        .expect("the engine takes the clip")
        .wait()
        .expect("the offline transcription finishes");
    // Silence may transcribe to nothing or to hallucinated text; this only
    // checks the pipeline runs and reports its source.
    assert_eq!(transcribed.source, gguf_asr::Source::Offline);
}

#[test]
fn finishes_a_stream_with_the_complete_clip() {
    let engine = engine_or_skip!();
    let mut stream = match engine.begin() {
        Some(stream) => stream,
        None => {
            // A CPU-only device never streams (a stream would re-encode each
            // overlapping window); the offline path covers it.
            return;
        }
    };
    stream.feed(&[0.0; 24_000]);
    let transcribed = engine
        .finish(Some(stream), vec![0.0; 24_000])
        .expect("the engine takes the finish")
        .wait()
        .expect("the finish produces text or falls back to the clip");
    assert!(
        transcribed.source == gguf_asr::Source::Stream
            || matches!(transcribed.source, gguf_asr::Source::Fallback(_)),
        "a finish comes from the stream or its whole-clip fallback: {:?}",
        transcribed.source
    );
}

#[test]
fn transcribes_with_timings() {
    let engine = engine_or_skip!();
    // Background work yields to a request sent before it; with one shared
    // engine other tests' streams can hold it, so retry until it runs.
    let deadline = Instant::now() + std::time::Duration::from_secs(120);
    let transcript = loop {
        let run = engine
            .background(|model| model.transcribe_timed(vec![0.0; 24_000]))
            .expect("the engine is running");
        match run {
            Some(result) => break result.expect("the timed transcription runs"),
            None if Instant::now() > deadline => {
                panic!("background work stayed preempted for two minutes")
            }
            None => continue,
        }
    };
    assert!(
        transcript.text.len() <= 4_096,
        "a 1.5 s clip cannot run away"
    );
}

/// Reads a wav as 16 kHz mono f32 (any input rate/format hound takes).
fn wav_samples(path: &str) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path)
        .unwrap_or_else(|error| panic!("could not open {path}: {error}"));
    let spec = reader.spec();
    let mut samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().map(Result::unwrap).collect(),
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|sample| sample.unwrap() as f32 / max)
                .collect()
        }
    };
    let channels = usize::from(spec.channels);
    if channels > 1 {
        samples = samples
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect();
    }
    if spec.sample_rate != gguf_asr::SAMPLE_RATE {
        samples = gguf_asr::audio::resample(&samples, spec.sample_rate)
            .expect("the wav's sample rate is resampleable");
    }
    samples
}

/// Loads the model, transcribes a short speech wav whole, expects text.
/// `GGUFASR_WAV` overrides the clip (default: wxasr's first short TTS
/// sample, whose spoken text is known Chinese).
#[test]
fn transcribes_a_speech_wav_end_to_end() {
    let engine = engine_or_skip!();
    let wav = std::env::var("GGUFASR_WAV").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../wxasr-tiny/tests/data/tts_short_1.wav"
        )
        .to_string()
    });
    if !std::path::Path::new(&wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let samples = wav_samples(&wav);
    assert!(
        samples.len() > gguf_asr::SAMPLE_RATE as usize,
        "the clip must hold real speech"
    );
    let started = Instant::now();
    let transcribed = engine
        .transcribe_clip(samples)
        .expect("the engine takes the clip")
        .wait()
        .expect("the transcription finishes");
    println!(
        "model={} device={} total_ms={} text={:?}",
        std::env::var("GGUFASR_MODEL").as_deref().unwrap_or("?"),
        std::env::var("GGUFASR_DEVICE").unwrap_or_default(),
        started.elapsed().as_millis(),
        transcribed.text()
    );
    assert!(
        !transcribed.text().trim().is_empty(),
        "a speech clip must transcribe to text"
    );
}

/// A vocabulary is the model's to use: the engine reports whether it takes
/// one, and terms never break a run. A glossary of names the clip never says
/// leaves the transcript's words standing, on a model that takes them as on
/// one that ignores them.
#[test]
fn a_vocabulary_leaves_a_transcript_standing() {
    let engine = engine_or_skip!();
    let wav = std::env::var("GGUFASR_WAV").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../wxasr-tiny/tests/data/tts_short_1.wav"
        )
        .to_string()
    });
    if !std::path::Path::new(&wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let samples = wav_samples(&wav);
    let transcribe = || {
        engine
            .transcribe_clip(samples.clone())
            .expect("the engine takes the clip")
            .wait()
            .expect("the transcription finishes")
            .text()
            .to_owned()
    };
    let plain = transcribe();
    let terms = ["Kubernetes", "gRPC", "PostgreSQL"]
        .iter()
        .map(|term| term.to_string())
        .collect();
    engine.set_vocabulary(terms);
    let biased = transcribe();
    println!(
        "accepts_vocabulary={} plain={plain:?} with_vocabulary={biased:?}",
        engine.accepts_vocabulary()
    );
    let words = |text: &str| {
        text.split_whitespace()
            .filter(|word| word.chars().any(|c| c.is_alphanumeric()))
            .map(|word| word.to_lowercase())
            .collect::<std::collections::HashSet<_>>()
    };
    let plain = words(&plain);
    let kept = plain.intersection(&words(&biased)).count();
    assert!(
        plain.is_empty() || kept * 2 >= plain.len(),
        "at least half of the transcript's words survive a glossary of names"
    );
    engine.set_vocabulary(Vec::new());
}

/// A model without the DIARIZE role is rejected by the library's own truth
/// (`diarize_info`), not by any gate of ours: the Silero VAD GGUF (1.2 MB,
/// always cheap to load) has no diarize role. `GGUFASR_VAD_MODEL` overrides
/// the models-directory copy; independent of `GGUFASR_MODEL`.
#[test]
fn a_model_without_the_diarize_role_is_rejected_by_diarize_info() {
    let path = match std::env::var("GGUFASR_VAD_MODEL") {
        Ok(path) if !path.is_empty() => path,
        _ => r"G:\env\model\asr\silero-vad-v6.2-F32.gguf".to_string(),
    };
    if !std::path::Path::new(&path).is_file() {
        eprintln!("skipping: {path} does not exist");
        return;
    }
    let error = match gguf_asr::Diarizer::load(std::path::Path::new(&path), device_choice()) {
        Err(error) => format!("{error:#}"),
        Ok(_) => panic!("a VAD model must not load as a diarizer"),
    };
    assert!(error.contains("has no diarize role"), "{error}");
}

/// A diarize model that fails to load degrades to an ASR-only engine: the
/// load succeeds, `diarizes` is false, and transcription is untouched. One
/// extra model load, so it stays gated on `GGUFASR_MODEL`.
#[test]
fn a_failed_diarize_load_degrades_to_no_diarization() {
    let Some(path) = model_path() else {
        return;
    };
    let engine = Engine::load_with_diarize(
        &spec_for(&path),
        device_choice(),
        Some(std::path::Path::new("no-such-diarize-model.gguf")),
    )
    .expect("the ASR engine loads without the diarize model");
    assert!(!engine.diarizes());
    let transcribed = engine
        .transcribe_clip(vec![0.0; 24_000])
        .expect("the engine takes the clip")
        .wait()
        .expect("the offline transcription finishes");
    assert_eq!(transcribed.source, gguf_asr::Source::Offline);
}

/// Diarize + merge smoke on a speech wav: turns from the diarize model, then
/// the same clip transcribed with the turns merged into its segments. Gated
/// on `GGUFASR_DIARIZE_MODEL` next to `GGUFASR_MODEL` (the shared engine
/// carries the diarize model only when both are set).
#[test]
fn diarizes_a_speech_wav_and_merges_into_the_transcript() {
    let engine = engine_or_skip!();
    if !engine.diarizes() {
        return; // no GGUFASR_DIARIZE_MODEL
    }
    let wav = std::env::var("GGUFASR_WAV").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../wxasr-tiny/tests/data/tts_short_1.wav"
        )
        .to_string()
    });
    if !std::path::Path::new(&wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let samples = wav_samples(&wav);
    assert!(
        samples.len() > gguf_asr::SAMPLE_RATE as usize,
        "the clip must hold real speech"
    );
    let started = Instant::now();
    let turns = engine
        .diarize(&samples)
        .expect("the engine takes the diarize job")
        .wait()
        .expect("the diarize run finishes");
    let diarize_ms = started.elapsed().as_millis();
    println!(
        "diarize: {}s clip in {diarize_ms}ms, {} turns: {:?}",
        samples.len() / gguf_asr::SAMPLE_RATE as usize,
        turns.len(),
        turns
    );
    let transcribed = engine
        .transcribe_clip_turns(samples, turns.clone(), gguf_asr::SpeakerSplit::Auto)
        .expect("the engine takes the clip")
        .wait()
        .expect("the transcription finishes");
    println!(
        "text={:?} segments={:?}",
        transcribed.text(),
        transcribed.transcript.segments
    );
    assert!(
        !transcribed.text().trim().is_empty(),
        "a speech clip must transcribe to text"
    );
    // Turns and segments come from the same audio, so where both exist at
    // least one segment must carry its speaker.
    if !turns.is_empty() && !transcribed.transcript.segments.is_empty() {
        assert!(
            transcribed
                .transcript
                .segments
                .iter()
                .any(|segment| segment.speaker.is_some()),
            "overlapping turns and segments produced no attribution: {:?}",
            transcribed.transcript.segments
        );
    }
}

/// Piecewise split on a real two-speaker mix (upstream Sortformer sample):
/// when the diarize run separates two speakers, the clip must commit
/// per-speaker segments — a text-only model (qwen) answers one segment per
/// run however many people spoke, so this only passes through the
/// `split_transcript` path in `transcribe_clip_turns`. Gated like the merge
/// smoke above; also skips when the mix itself does not separate.
#[test]
fn a_two_speaker_clip_splits_into_speaker_segments() {
    let engine = engine_or_skip!();
    if !engine.diarizes() {
        return; // no GGUFASR_DIARIZE_MODEL
    }
    let wav = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sortformer-2spk-mix.wav"
    );
    if !std::path::Path::new(wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let samples = wav_samples(wav);
    let turns = engine
        .diarize(&samples)
        .expect("the engine takes the diarize job")
        .wait()
        .expect("the diarize run finishes");
    println!(
        "{}s clip: {} turns: {:?}",
        samples.len() / gguf_asr::SAMPLE_RATE as usize,
        turns.len(),
        turns
    );
    let mut speakers: Vec<u32> = Vec::new();
    for turn in &turns {
        if !speakers.contains(&turn.speaker) {
            speakers.push(turn.speaker);
        }
    }
    if speakers.len() < 2 {
        eprintln!("skipping: the mix did not separate into two speakers");
        return;
    }
    let clip_ms = (samples.len() / gguf_asr::SAMPLE_RATE as usize * 1000) as i64;
    let transcribed = engine
        .transcribe_clip_turns(samples, turns, gguf_asr::SpeakerSplit::Auto)
        .expect("the engine takes the clip")
        .wait()
        .expect("the transcription finishes");
    let segments = &transcribed.transcript.segments;
    println!("text={:?} segments={:?}", transcribed.text(), segments);
    assert!(
        !transcribed.text().trim().is_empty(),
        "a speech mix must transcribe to text"
    );
    assert!(
        segments.len() >= 2,
        "two speakers must yield at least one segment each: {segments:?}"
    );
    assert!(
        segments
            .iter()
            .all(|segment| !segment.text.trim().is_empty()),
        "every piece must carry text: {segments:?}"
    );
    let attributed: std::collections::HashSet<_> = segments
        .iter()
        .filter_map(|segment| segment.speaker)
        .collect();
    assert!(
        attributed.len() >= 2,
        "at least two distinct speakers on the segments: {segments:?}"
    );
    assert!(
        segments.iter().all(|segment| {
            segment.start_ms >= 0 && segment.end_ms <= clip_ms && segment.start_ms < segment.end_ms
        }),
        "piece spans stay inside the clip: {segments:?}"
    );
    // 起点单调即可:整段切分路径(qwen)的片严格平铺,但混合段重切路径
    // 保留 whisper 自身分段,段界允许与重切片轻微重叠;None 片是
    // Sortformer 未归属间隙的设计内产物
    for pair in segments.windows(2) {
        assert!(
            pair[0].start_ms <= pair[1].start_ms,
            "segments stay in start order: {segments:?}"
        );
    }
}

/// `transcribe_clip_diarized` is the one-call batch form: one whole-clip
/// diarize run feeding the speaker-attributed transcription. Where the manual
/// composition above drives the pieces, this locks the composition itself —
/// the transcript comes back attributed, which the plain one-shot
/// (`transcribe_clip`) never is. Gated the same way; also skips when the mix
/// itself does not separate.
#[test]
fn transcribe_clip_diarized_attributes_speakers() {
    let engine = engine_or_skip!();
    if !engine.diarizes() {
        return; // no GGUFASR_DIARIZE_MODEL
    }
    let wav = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sortformer-2spk-mix.wav"
    );
    if !std::path::Path::new(wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let samples = wav_samples(wav);
    let started = Instant::now();
    let transcript = engine
        .transcribe_clip_diarized(samples)
        .expect("the diarized one-shot finishes");
    println!(
        "diarized one-shot: {} segments in {} ms: {:?}",
        transcript.segments.len(),
        started.elapsed().as_millis(),
        transcript.text
    );
    assert!(
        !transcript.text.trim().is_empty(),
        "a speech mix must transcribe to text"
    );
    assert!(
        transcript
            .segments
            .iter()
            .all(|segment| !segment.text.trim().is_empty()),
        "every segment must carry text: {:?}",
        transcript.segments
    );
    assert!(
        transcript
            .segments
            .iter()
            .any(|segment| segment.speaker.is_some()),
        "the diarized one-shot attributes at least one speaker: {:?}",
        transcript.segments
    );
}

/// Without a diarize model the same call must answer with the plain one-shot
/// transcript instead of failing — the degrade path callers rely on when the
/// Sortformer model is absent or its load failed. Runs only when the shared
/// engine carries no diarize model (unset `GGUFASR_DIARIZE_MODEL`).
#[test]
fn transcribe_clip_diarized_degrades_without_a_diarize_model() {
    let engine = engine_or_skip!();
    if engine.diarizes() {
        return; // shared engine carries the diarize model; nothing to degrade
    }
    let wav = std::env::var("GGUFASR_WAV").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../wxasr-tiny/tests/data/tts_short_1.wav"
        )
        .to_string()
    });
    if !std::path::Path::new(&wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let samples = wav_samples(&wav);
    let transcript = engine
        .transcribe_clip_diarized(samples)
        .expect("the one-shot degrades to the plain transcription");
    assert!(
        !transcript.text.trim().is_empty(),
        "the degraded one-shot still transcribes: {:?}",
        transcript.text
    );
    assert!(
        transcript
            .segments
            .iter()
            .all(|segment| segment.speaker.is_none()),
        "no diarize model means no speaker on any segment: {:?}",
        transcript.segments
    );
}

/// One diarize turn as a comparison reads it: `[start, end)` in ms and its
/// speaker.
type Turn = (i64, i64, u32);

fn turns_of(segments: &[transcribe_cpp::SpeakerSegment]) -> Vec<Turn> {
    segments
        .iter()
        .filter(|segment| segment.speaker_id > 0)
        .map(|segment| (segment.t0_ms, segment.t1_ms, segment.speaker_id as u32))
        .collect()
}

/// Waits for the diarize stream to publish the update of the feed just sent
/// (it publishes once per feed) and answers with it; `Err` once the stream
/// failed instead.
fn next_update(
    diarizer: &gguf_asr::StreamingDiarizer,
    seen: &Arc<Vec<gguf_asr::SpeakerTurn>>,
) -> Result<Arc<Vec<gguf_asr::SpeakerTurn>>, String> {
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let turns = diarizer.turns();
        if !Arc::ptr_eq(&turns, seen) {
            return Ok(turns);
        }
        if diarizer.state() == gguf_asr::StreamState::Failed {
            return Err(diarizer.failure().unwrap_or_default());
        }
        assert!(
            Instant::now() < deadline,
            "the diarize stream published nothing for two minutes"
        );
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Streaming diarization on the upstream two-speaker mix, gated on
/// `GGUFASR_DIARIZE_MODEL`; its last part also needs `GGUFASR_MODEL` to be a
/// word-timed model.
///
/// The stream takes the mix in 200 ms blocks and every block is waited for,
/// so a block's wait is its own compute: the blocks that advance the water
/// mark each time one 480 ms chunk of the real-time preset. Measured: the
/// water mark's lag behind the fed audio (upstream: at most 1.06 s), what a
/// chunk costs (less than its 480 ms of audio, or the stream cannot keep up
/// with live audio), and — the Vulkan check of a promise upstream verified on
/// CPU and Metal only — that the flush equals one offline run with the same
/// preset. A word-timed model's timed transcript of the mix is then cut by
/// the flushed turns between speakers, as the gguf backend's streaming
/// commits cut it.
#[test]
fn a_diarize_stream_keeps_up_and_flushes_to_the_offline_run() {
    let Some(diarize) = diarize_path() else {
        return;
    };
    let wav = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sortformer-2spk-mix.wav"
    );
    if !std::path::Path::new(wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let device = device_choice();
    if device == Device::Cpu {
        eprintln!("skipping: the real-time preset cannot keep up on a CPU");
        return;
    }
    let samples = wav_samples(wav);
    let clip_ms = samples.len() as i64 / 16;

    let diarizer = gguf_asr::StreamingDiarizer::spawn(&diarize, device)
        .unwrap_or_else(|error| panic!("could not start a diarize stream on {diarize}: {error:#}"));
    let mut seen = diarizer.turns();
    let (mut fed_samples, mut processed_ms, mut max_lag_ms) = (0_usize, 0_i64, 0_i64);
    // How long each block that advanced the water mark waited — one chunk's
    // compute — and how far the water mark trailed the fed audio after it.
    let mut chunks: Vec<(u128, i64)> = Vec::new();
    let (mut load_ms, mut quiet_ms, mut first) = (0_u128, 0_u128, true);
    for block in samples.chunks(3_200) {
        let started = Instant::now();
        diarizer.feed(block);
        fed_samples += block.len();
        match next_update(&diarizer, &seen) {
            Ok(turns) => seen = turns,
            Err(failure) if failure.contains("GPU") => {
                eprintln!("skipping: no GPU here for the diarize stream ({failure})");
                return;
            }
            Err(failure) => panic!("the diarize stream failed: {failure}"),
        }
        let waited = started.elapsed().as_millis();
        let lag_ms = fed_samples as i64 / 16 - diarizer.processed_ms();
        if first {
            // The first block also waited for the model to load.
            load_ms = waited;
            first = false;
        } else if diarizer.processed_ms() > processed_ms {
            chunks.push((waited, lag_ms));
        } else {
            quiet_ms = quiet_ms.max(waited);
        }
        processed_ms = diarizer.processed_ms();
        max_lag_ms = max_lag_ms.max(lag_ms);
    }
    let started = Instant::now();
    let flushed = diarizer.flush().expect("the diarize stream flushes");
    let flush_ms = started.elapsed().as_millis();
    assert_eq!(diarizer.state(), gguf_asr::StreamState::Flushed);
    assert_eq!(
        diarizer.processed_ms(),
        clip_ms,
        "the flush covers everything fed"
    );
    assert!(
        !chunks.is_empty(),
        "the clip is long enough to diarize chunks"
    );
    // The first chunk also warms the GPU up; the rest are the steady state.
    let (&(first_chunk_ms, _), steady) = chunks.split_first().expect("at least one chunk");
    let steady_ms: Vec<u128> = steady.iter().map(|(waited, _)| *waited).collect();
    let steady_mean_ms = steady_ms.iter().sum::<u128>() / steady_ms.len().max(1) as u128;
    let steady_max_ms = steady_ms.iter().max().copied().unwrap_or_default();
    println!(
        "diarize stream ({device:?}): {clip_ms} ms in {} blocks, load {load_ms} ms; {} chunks of \
         480 ms audio: first {first_chunk_ms} ms (warm-up), then mean {steady_mean_ms} ms, max \
         {steady_max_ms} ms; other blocks max {quiet_ms} ms; water mark lag max {max_lag_ms} ms; \
         flush {flush_ms} ms",
        samples.len().div_ceil(3_200),
        chunks.len(),
    );
    assert!(
        max_lag_ms <= 1_100,
        "the water mark trails the fed audio by at most 1.06 s, not {max_lag_ms} ms"
    );
    assert!(
        steady_mean_ms < 480,
        "in steady state a 480 ms chunk must take less than its own audio on average, not \
         {steady_mean_ms} ms"
    );

    let streamed: Vec<Turn> = flushed
        .iter()
        .map(|turn| (turn.start_ms, turn.end_ms, turn.speaker))
        .collect();
    if diarize.to_ascii_lowercase().contains("sortformer") {
        // One offline run with the preset the stream began with, on a model
        // of its own: upstream promises it equals the flush.
        let model = transcribe_cpp::Model::load_with(
            std::path::Path::new(&diarize),
            &transcribe_cpp::ModelOptions {
                backend: transcribe_cpp::Backend::Auto,
                ..Default::default()
            },
        )
        .unwrap_or_else(|error| panic!("could not load {diarize}: {error:?}"));
        let device_type = model.device().map(|device| device.device_type);
        println!("offline run with the same preset on {device_type:?}");
        let mut session = model
            .diarize_session()
            .expect("the model opens a diarize session");
        let options = transcribe_cpp::DiarizeOptions {
            family: Some(transcribe_cpp::DiarizeExtension::Sortformer(
                transcribe_cpp::SortformerDiarizeOptions {
                    preset: Some(transcribe_cpp::SortformerPreset::LowLatency),
                },
            )),
        };
        let run = session
            .run(&samples, &options)
            .expect("the offline run finishes");
        assert_eq!(
            streamed,
            turns_of(&run),
            "the flush equals one offline run with the same preset"
        );
    }
    // The engine's offline preset next to it, for the record.
    let mut offline = gguf_asr::Diarizer::load(std::path::Path::new(&diarize), device)
        .expect("the diarize model loads");
    let batch: Vec<Turn> = offline
        .run(&samples)
        .expect("the offline run finishes")
        .iter()
        .map(|turn| (turn.start_ms, turn.end_ms, turn.speaker))
        .collect();
    println!("flush, low latency:     {streamed:?}");
    println!("run, very high latency: {batch:?}");
    let speakers: std::collections::BTreeSet<u32> =
        streamed.iter().map(|(_, _, speaker)| *speaker).collect();
    assert!(
        speakers.len() >= 2,
        "the mix separates into two speakers: {streamed:?}"
    );

    let Some(engine) = shared_engine() else {
        return;
    };
    if engine.timestamps() != gguf_asr::TimestampLevel::Word {
        println!(
            "{} gives no word timings; the cut between speakers is not exercised",
            model_path().unwrap_or_default()
        );
        return;
    }
    let timed = engine
        .transcribe_clip_timed(samples.clone())
        .expect("the engine takes the clip")
        .wait()
        .expect("the timed transcription finishes")
        .transcript;
    let cut = gguf_asr::resegment_by_speakers(&timed, &flushed);
    let row = |row: &gguf_asr::TranscriptSegment| (row.start_ms, row.end_ms, row.speaker);
    println!(
        "timed: {} rows {:?}, {} words; the first: {:?}",
        timed.segments.len(),
        timed.segments.iter().map(row).collect::<Vec<_>>(),
        timed.words.len(),
        timed
            .words
            .iter()
            .take(8)
            .map(|word| (word.start_ms, word.end_ms, word.text.as_str()))
            .collect::<Vec<_>>()
    );
    println!(
        "cut: {} rows {:?}",
        cut.segments.len(),
        cut.segments.iter().map(row).collect::<Vec<_>>()
    );
    assert_eq!(cut.text, timed.text, "cutting rows leaves the text");
    let speakers: std::collections::BTreeSet<u32> = cut
        .segments
        .iter()
        .filter_map(|segment| segment.speaker)
        .collect();
    assert!(
        speakers.len() >= 2,
        "the stream's turns cut the word-timed transcript between speakers"
    );
}

/// Two sessions stream two instances of the diarize model at once: a model
/// hosts one live stream, so every session loads one of its own. Gated like
/// the test above. Both take the mix, block by interleaved block, and must
/// each answer with the same turns, neither in the other's way.
#[test]
fn two_diarize_streams_run_side_by_side() {
    let Some(diarize) = diarize_path() else {
        return;
    };
    let wav = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/sortformer-2spk-mix.wav"
    );
    if !std::path::Path::new(wav).is_file() {
        eprintln!("skipping: {wav} does not exist");
        return;
    }
    let device = device_choice();
    if device == Device::Cpu {
        eprintln!("skipping: the real-time preset cannot keep up on a CPU");
        return;
    }
    let samples = wav_samples(wav);
    let clip_ms = samples.len() as i64 / 16;
    let start = || gguf_asr::StreamingDiarizer::spawn(&diarize, device);
    let (first, second) = match (start(), start()) {
        (Ok(first), Ok(second)) => (first, second),
        (Err(error), _) | (_, Err(error)) if format!("{error:#}").contains("GPU") => {
            eprintln!("skipping: no GPU here for the diarize stream ({error:#})");
            return;
        }
        (Err(error), _) | (_, Err(error)) => {
            panic!("could not start two diarize streams: {error:#}")
        }
    };
    let (mut seen_first, mut seen_second) = (first.turns(), second.turns());
    for block in samples.chunks(3_200) {
        first.feed(block);
        second.feed(block);
        match (
            next_update(&first, &seen_first),
            next_update(&second, &seen_second),
        ) {
            (Ok(seen), Ok(other)) => {
                seen_first = seen;
                seen_second = other;
            }
            (Err(failure), _) | (_, Err(failure)) => {
                panic!("a diarize stream failed beside another: {failure}")
            }
        }
    }
    let flushed_first = first.flush().expect("the first stream flushes");
    let flushed_second = second.flush().expect("the second stream flushes");
    assert_eq!(first.processed_ms(), clip_ms);
    assert_eq!(second.processed_ms(), clip_ms);
    let turns = |turns: &[gguf_asr::SpeakerTurn]| {
        turns
            .iter()
            .map(|turn| (turn.start_ms, turn.end_ms, turn.speaker))
            .collect::<Vec<Turn>>()
    };
    let (first, second) = (turns(&flushed_first), turns(&flushed_second));
    assert!(!first.is_empty(), "the mix diarizes");
    assert_eq!(
        first, second,
        "two streams of the same audio answer the same, neither in the other's way"
    );
}
