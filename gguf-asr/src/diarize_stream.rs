//! Streaming speaker diarization on a model instance of the caller's own,
//! loaded and driven on a thread of its own, next to the ASR engine.
//!
//! transcribe.cpp 0.6 streams a diarize model through
//! `DiarizeSession::stream()`. The binding lends the stream the session
//! (`DiarizeStream<'s>` borrows it) and a model hosts one live stream at a
//! time, so a session that streams would keep every other session off that
//! model. [`StreamingDiarizer`] therefore loads its own instance and keeps
//! model, session and stream on one thread, where nothing else touches
//! them. The ASR model computes on the engine's thread meanwhile:
//! different models compute in parallel (transcribe.cpp `docs/roles.md`).
//!
//! What the caller sees is the water mark — the session time through which
//! the turns are final — and every turn since the session began. A feed is
//! one compute; no lock is held between feeds. The low-latency presets trail
//! the audio by about a second (Sortformer: at most 1.06 s, in 480 ms
//! steps), so a segment's speakers are final about a second after the
//! segment ends.
//!
//! [`flush`](StreamingDiarizer::flush) ends the stream, as it does upstream:
//! it closes the open turns and equals one offline run over everything fed.
//! A stream that failed, or was flushed, stays that way; spawn a new
//! [`StreamingDiarizer`] for the next session.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use eyre::{Context, Result, bail, eyre};
use transcribe_cpp::{
    Backend, DeviceType, DiarizeExtension, DiarizeOptions, DiarizeSession, DiarizeUpdate, Model,
    ModelOptions, Nemotron3DiarDiarizeOptions, Nemotron3DiarPreset, SortformerDiarizeOptions,
    SortformerPreset,
};

use crate::diarize::SpeakerTurn;
use crate::local_transcriber::{Device, init_backends};

/// How long a caller waits for the answer to a [`StreamingDiarizer::flush`]:
/// the queued feeds, then the flush, behind a model that may still be
/// loading.
const FLUSH_DEADLINE: Duration = Duration::from_secs(30);
/// How long dropping one waits for its thread: a feed or a load that is
/// still running is left to finish on its own, as the engine does.
const DROP_DEADLINE: Duration = Duration::from_secs(2);

/// Where a [`StreamingDiarizer`] stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamState {
    /// The model is loading; feeds queue up behind it.
    Loading,
    /// The stream takes audio; turns grow with every feed.
    Live,
    /// Ended by a flush, which answered with the final turns.
    Flushed,
    /// Ended by a failed load, feed or flush; [`StreamingDiarizer::failure`]
    /// says why.
    Failed,
    /// Ended without a flush, because its last handle was dropped.
    Closed,
}

enum Command {
    Feed(Vec<f32>),
    Flush(SyncSender<Result<Arc<Vec<SpeakerTurn>>, String>>),
}

struct Shared {
    state: Mutex<(StreamState, Option<String>)>,
    /// Session time (ms) through which the turns are final. Read on every
    /// pushed block, so it stays clear of the lock.
    processed_ms: AtomicI64,
    /// Every turn since the stream began, as of the latest feed.
    turns: Mutex<Arc<Vec<SpeakerTurn>>>,
}

impl Shared {
    fn new() -> Self {
        Self {
            state: Mutex::new((StreamState::Loading, None)),
            processed_ms: AtomicI64::new(0),
            turns: Mutex::new(Arc::new(Vec::new())),
        }
    }

    fn set(&self, state: StreamState) {
        self.state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .0 = state;
    }

    fn fail(&self, reason: String) {
        let mut held = self.state.lock().unwrap_or_else(|error| error.into_inner());
        held.0 = StreamState::Failed;
        held.1.get_or_insert(reason);
    }

    fn turns(&self) -> Arc<Vec<SpeakerTurn>> {
        self.turns
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    fn publish(&self, update: &DiarizeUpdate) {
        self.processed_ms
            .store(update.processed_ms, Ordering::Release);
        *self.turns.lock().unwrap_or_else(|error| error.into_inner()) =
            Arc::new(update.segments.iter().filter_map(segment_to_turn).collect());
    }
}

fn segment_to_turn(segment: &transcribe_cpp::SpeakerSegment) -> Option<SpeakerTurn> {
    let speaker = u32::try_from(segment.speaker_id).ok()?;
    (segment.speaker_id > 0).then_some(SpeakerTurn {
        start_ms: segment.t0_ms,
        end_ms: segment.t1_ms,
        speaker,
        p: segment.p,
    })
}

/// One session's streaming diarizer: a diarize model of its own on a thread
/// of its own. Create one per session that streams; feed it the session's
/// 16 kHz mono audio in order, from its first sample — the water mark and
/// the turns are relative to that first sample.
pub struct StreamingDiarizer {
    shared: Arc<Shared>,
    commands: Option<Sender<Command>>,
    thread: Option<JoinHandle<()>>,
}

impl StreamingDiarizer {
    /// Loads the diarize model at `path` for streaming, on a thread of its
    /// own. What can be known without the weights is checked here, so an
    /// unusable model is refused at once: a CPU device (the low-latency
    /// presets compute about one 480 ms chunk per 490 ms on an 8-core CPU,
    /// which is no way to keep up with live audio), a missing file, a model
    /// without the diarize role, or one that does not stream. A load that
    /// fails later, or a stream that dies, shows up as
    /// [`StreamState::Failed`] with [`Self::failure`].
    pub fn spawn(path: impl Into<PathBuf>, device: Device) -> Result<Self> {
        let path = path.into();
        if device == Device::Cpu {
            bail!(
                "streaming diarization needs a GPU: on a CPU the low-latency preset computes at about the speed of the audio itself"
            );
        }
        if !path.is_file() {
            bail!("the diarize model {} does not exist", path.display());
        }
        init_backends(device)?;
        let model = Model::load_with(
            &path,
            &ModelOptions {
                backend: Backend::Cpu,
                metadata_only: true,
                ..Default::default()
            },
        )
        .with_context(|| format!("could not read the diarize model {}", path.display()))?;
        let info = model
            .diarize_info()
            .with_context(|| format!("{} has no diarize role", path.display()))?;
        if !info.supports_streaming {
            bail!("{} does not support streaming diarization", path.display());
        }

        let shared = Arc::new(Shared::new());
        let (commands, receiver) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("ggufasr-diarize".into())
            .spawn({
                let shared = shared.clone();
                move || run(path, shared, receiver)
            })
            .context("could not start the diarize thread")?;
        Ok(Self {
            shared,
            commands: Some(commands),
            thread: Some(thread),
        })
    }

    /// Where the stream stands.
    pub fn state(&self) -> StreamState {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .0
    }

    /// Why the stream is [`StreamState::Failed`].
    pub fn failure(&self) -> Option<String> {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .1
            .clone()
    }

    /// The session time (ms) through which the turns are final: 0 until the
    /// first chunk is diarized. It trails the audio fed by the preset's
    /// look-ahead.
    pub fn processed_ms(&self) -> i64 {
        self.shared.processed_ms.load(Ordering::Acquire)
    }

    /// Every turn since the stream began, as of the latest feed — all of
    /// them, as upstream returns them: the ones that end at
    /// [`Self::processed_ms`] are still open, the rest are final. Speaker
    /// ids are stable for the whole stream.
    pub fn turns(&self) -> Arc<Vec<SpeakerTurn>> {
        self.shared.turns()
    }

    /// Queues 16 kHz mono audio for the stream, in order. The thread feeds
    /// it as it comes; audio queued ahead of an ended stream is dropped.
    pub fn feed(&self, pcm: &[f32]) {
        if pcm.is_empty() {
            return;
        }
        if let Some(commands) = &self.commands {
            let _ = commands.send(Command::Feed(pcm.to_vec()));
        }
    }

    /// Ends the stream once everything fed is diarized and answers with the
    /// final turns, every turn closed. A second call answers with the same
    /// turns. A stream that failed answers with its failure.
    pub fn flush(&self) -> Result<Arc<Vec<SpeakerTurn>>> {
        match self.state() {
            StreamState::Flushed => return Ok(self.turns()),
            StreamState::Failed => bail!(self.failure().unwrap_or_default()),
            StreamState::Closed => bail!("this diarize stream is closed"),
            StreamState::Loading | StreamState::Live => {}
        }
        let (reply, answer) = mpsc::sync_channel(1);
        let Some(commands) = &self.commands else {
            bail!("this diarize stream is closed");
        };
        commands
            .send(Command::Flush(reply))
            .map_err(|_| eyre!("the diarize thread is gone"))?;
        match answer.recv_timeout(FLUSH_DEADLINE) {
            Ok(result) => result.map_err(eyre::Report::msg),
            // The thread answers before it exits, so a reply that never
            // comes is a failure that raced the answer, or a wedged model.
            Err(_) => match self.failure() {
                Some(reason) => bail!("{reason}"),
                None => bail!("the diarize stream did not flush in time"),
            },
        }
    }
}

impl Drop for StreamingDiarizer {
    fn drop(&mut self) {
        // The thread ends with its channel: it feeds what is queued, then
        // drops the stream and the model.
        drop(self.commands.take());
        let Some(thread) = self.thread.take() else {
            return;
        };
        let deadline = Instant::now() + DROP_DEADLINE;
        while !thread.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        if thread.is_finished() {
            let _ = thread.join();
        }
    }
}

/// The thread: load, begin, then feed or flush until the channel closes.
fn run(path: PathBuf, shared: Arc<Shared>, commands: Receiver<Command>) {
    let failure = match open(&path) {
        Ok((mut session, options)) => drive(&mut session, &options, &shared, &commands),
        Err(error) => Some(format!("{error:#}")),
    };
    match &failure {
        Some(reason) => shared.fail(reason.clone()),
        None => shared.set(StreamState::Closed),
    }
    // Whatever is still queued: a flush gets its answer, feeds are dropped.
    for command in commands.try_iter() {
        if let Command::Flush(reply) = command {
            let _ = reply.send(Err(failure
                .clone()
                .unwrap_or_else(|| "this diarize stream is closed".to_owned())));
        }
    }
}

/// Feeds and flushes until the channel closes; `Some` when the stream died.
fn drive(
    session: &mut DiarizeSession,
    options: &DiarizeOptions,
    shared: &Shared,
    commands: &Receiver<Command>,
) -> Option<String> {
    let mut stream = match session.stream(options) {
        Ok(stream) => stream,
        Err(error) => return Some(format!("could not begin the diarize stream: {error}")),
    };
    shared.set(StreamState::Live);
    while let Ok(command) = commands.recv() {
        match command {
            Command::Feed(pcm) => match stream.feed(&pcm) {
                Ok(update) => shared.publish(&update),
                Err(error) => {
                    // Upstream ends the stream on anything but rejected
                    // input, so one failure is the session's last.
                    tracing::warn!(%error, "the diarize stream failed");
                    return Some(format!("the diarize stream failed: {error}"));
                }
            },
            Command::Flush(reply) => {
                return match stream.flush() {
                    Ok(update) => {
                        shared.publish(&update);
                        shared.set(StreamState::Flushed);
                        let _ = reply.send(Ok(shared.turns()));
                        None
                    }
                    Err(error) => {
                        let _ =
                            reply.send(Err(format!("could not flush the diarize stream: {error}")));
                        Some(format!("could not flush the diarize stream: {error}"))
                    }
                };
            }
        }
    }
    None
}

/// Loads the model on a GPU and opens its diarize session, with the
/// real-time preset of whichever family the model is.
fn open(path: &Path) -> Result<(DiarizeSession, DiarizeOptions)> {
    let model = Model::load_with(
        path,
        &ModelOptions {
            backend: Backend::Auto,
            ..Default::default()
        },
    )
    .with_context(|| format!("could not load the diarize model {}", path.display()))?;
    let on_gpu = model.device().is_ok_and(|device| {
        matches!(
            device.device_type,
            DeviceType::Gpu | DeviceType::Igpu | DeviceType::Accel
        )
    });
    if !on_gpu {
        bail!(
            "the diarize model {} did not load on a GPU; streaming needs one",
            path.display()
        );
    }
    let info = model
        .diarize_info()
        .with_context(|| format!("{} has no diarize role", path.display()))?;
    if !info.supports_streaming {
        bail!("{} does not support streaming diarization", path.display());
    }
    let options = realtime_options(&model.arch());
    tracing::info!(
        path = path.display().to_string(),
        family = model.arch(),
        max_speakers = info.max_speakers,
        "loaded a diarize model for streaming"
    );
    let session = model
        .diarize_session()
        .context("could not open a diarize session")?;
    Ok((session, options))
}

/// The diarize options that keep a `family`'s stream about a second behind
/// the audio. The default preset of every family is its offline one (about
/// 30 s of look-ahead), useless for live audio.
fn realtime_options(family: &str) -> DiarizeOptions {
    let extension = match family {
        "sortformer" => DiarizeExtension::Sortformer(SortformerDiarizeOptions {
            preset: Some(SortformerPreset::LowLatency),
        }),
        "nemotron3_diar" => DiarizeExtension::Nemotron3Diar(Nemotron3DiarDiarizeOptions {
            preset: Some(Nemotron3DiarPreset::LowLatency),
        }),
        other => {
            tracing::warn!(
                family = other,
                "no real-time diarize preset is known for this family; the model's default one is used"
            );
            return DiarizeOptions::default();
        }
    };
    DiarizeOptions {
        family: Some(extension),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_device_is_refused_before_any_load() {
        let error = match StreamingDiarizer::spawn("whatever.gguf", Device::Cpu) {
            Ok(_) => panic!("a CPU device must be refused"),
            Err(error) => format!("{error:#}"),
        };
        assert!(error.contains("needs a GPU"), "{error}");
    }

    #[test]
    fn a_missing_model_is_refused_before_any_thread_starts() {
        let error = match StreamingDiarizer::spawn("no-such-diarize-model.gguf", Device::Gpu) {
            Ok(_) => panic!("a missing model must be refused"),
            Err(error) => format!("{error:#}"),
        };
        assert!(error.contains("does not exist"), "{error}");
    }

    #[test]
    fn every_real_time_family_gets_its_low_latency_preset() {
        assert!(matches!(
            realtime_options("sortformer").family,
            Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
                preset: Some(SortformerPreset::LowLatency)
            }))
        ));
        assert!(matches!(
            realtime_options("nemotron3_diar").family,
            Some(DiarizeExtension::Nemotron3Diar(
                Nemotron3DiarDiarizeOptions {
                    preset: Some(Nemotron3DiarPreset::LowLatency)
                }
            ))
        ));
        assert!(realtime_options("made_up").family.is_none());
    }

    #[test]
    fn a_turn_drops_non_speakers_and_keeps_the_rest() {
        let segment = |speaker_id: i32, t0_ms: i64, t1_ms: i64| transcribe_cpp::SpeakerSegment {
            speaker_id,
            t0_ms,
            t1_ms,
            p: f32::NAN,
        };
        let turns: Vec<SpeakerTurn> = [
            segment(1, 0, 100),
            segment(0, 100, 200),
            segment(2, 200, 300),
        ]
        .iter()
        .filter_map(segment_to_turn)
        .collect();
        assert_eq!(
            turns
                .iter()
                .map(|turn| (turn.speaker, turn.start_ms, turn.end_ms))
                .collect::<Vec<_>>(),
            [(1, 0, 100), (2, 200, 300)]
        );
    }
}
