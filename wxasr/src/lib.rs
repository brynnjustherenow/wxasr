//! Offline speech recognition for Rust: GGUF models through transcribe.cpp
//! (Whisper, Qwen3-ASR, Parakeet, … on Vulkan or Metal) and the WeChat IME
//! `.xnet` model in pure Rust.
//!
//! `wxasr` is the unified export of the
//! [wxasr](https://github.com/brynnjustherenow/wxasr) family of crates. Its
//! root is the unified async layer: a recognition session runs on a thread of
//! its own and streams [`AsrEvent`]s over a tokio channel —
//! [`Partial`](AsrEvent::Partial) is live text that may still change,
//! [`Commit`](AsrEvent::Commit) is a finalized segment after which the
//! session continues, [`End`](AsrEvent::End) is the last segment. The full
//! transcript is every `Commit` and `End` concatenated in order; the channel
//! closing, not `End`, marks the end of the session. Backends plug in through
//! [`AsrBackend`], sessions start with [`start_with`].
//!
//! The rest is one module per underlying crate, each behind a feature:
//!
//! | Module | Feature | Crate | What it is |
//! | --- | --- | --- | --- |
//! | `backend_gguf` | `gguf` (default) | `wxasr-async` | GGUF backend: Whisper, Qwen3-ASR, Parakeet, … on Vulkan or Metal |
//! | `gguf` | `gguf` (default) | `gguf-asr` | the inference stack itself: engine thread, streaming, offline clips, Silero VAD, speaker diarization |
//! | `provider` | `provider` (default) | `wxasr-provider` | microphone and desktop-loopback capture as 16 kHz mono `i16` |
//! | `backend_wxasr` | `tiny` | `wxasr-async` | backend for the WeChat IME `.xnet` model; `start` is its shortcut |
//! | `tiny` | `tiny` | `wxasr-tiny` | that model's pure-Rust inference, with no native dependencies |
//!
//! Every one of them is also published on its own; depend on a sub-crate
//! directly if that is all you need.
//!
//! # Build requirements
//!
//! Only the `gguf` feature has any: it compiles transcribe.cpp's C++ code, so
//! it needs **CMake** and, off Apple platforms, the **Vulkan SDK** (`VULKAN_SDK`
//! set, plus `LIB` and `INCLUDE` pointing into it on MSVC); Apple platforms
//! use Xcode's Metal toolchain. With `default-features = false` nothing native
//! is built.
//!
//! # Events
//!
//! The sequence is always `(Partial* Commit)* Partial* End?`, then the
//! channel closes. Empty segments emit nothing, so `End` is optional and
//! never arrives twice.
//!
//! ```no_run
//! use wxasr::{AsrBackend, AsrEvent, AsrEvents, AsrSession, AudioIn, Config, start_with};
//!
//! /// The smallest backend there is: it transcribes nothing.
//! struct Silent;
//!
//! impl AsrBackend for Silent {
//!     fn open(&self, _cfg: &Config, _audio: AudioIn) -> eyre::Result<Box<dyn AsrSession>> {
//!         Ok(Box::new(Silent))
//!     }
//! }
//!
//! impl AsrSession for Silent {
//!     fn push(&mut self, _pcm: &[i16], _out: &mut dyn AsrEvents) {}
//!     fn finish(&mut self, _out: &mut dyn AsrEvents) {}
//! }
//!
//! # async fn listen() {
//! let (asr, mut events) = start_with(Box::new(Silent), Config::default(), AudioIn::MONO_16K);
//! asr.push(&[0_i16; 320]); // 20 ms of 16 kHz mono, straight from the capture callback
//! asr.finish(); // end the session
//! while let Some(event) = events.recv().await {
//!     match event {
//!         AsrEvent::Partial(text) => println!("… {}", text.content), // live, may change
//!         AsrEvent::Commit(text) | AsrEvent::End(text) => println!("{}", text.content),
//!     }
//! }
//! // The channel closing is the end of the session.
//! # }
//! ```
//!
//! With the `gguf` feature, streaming a model is a few lines on top of this —
//! see the example on `backend_gguf`.

// Each underlying crate sits in a module of its own, behind its feature, so
// nothing of theirs collides at the root (two of them export `Resampler`).
#[cfg(feature = "tiny")]
pub mod tiny {
    //! The WeChat IME `.xnet` model, pure Rust (`wxasr-tiny`).
    pub use wxasr_tiny::*;
}

#[cfg(feature = "provider")]
pub mod provider {
    //! Microphone and desktop-loopback capture (`wxasr-provider`).
    //!
    //! ```no_run
    //! use std::sync::Arc;
    //! use wxasr::provider::{AudioSource, Microphone};
    //!
    //! # fn main() -> wxasr::provider::Result<()> {
    //! let (tx, rx) = std::sync::mpsc::channel();
    //! let mut capture = Microphone::new().start(None, Arc::new(move |pcm: &[i16]| {
    //!     let _ = tx.send(pcm.to_vec()); // the callback runs on the audio thread: keep it short
    //! }))?;
    //! // … forward rx to `AsrHandle::push`, then:
    //! capture.stop();
    //! # Ok(())
    //! # }
    //! ```
    pub use wxasr_provider::*;
}

#[cfg(feature = "gguf")]
pub mod gguf {
    //! The GGUF inference stack (`gguf-asr`): [`Engine`] with its dedicated
    //! thread, offline and streaming transcription, [`SileroVad`] endpointing,
    //! Sortformer diarization.
    //!
    //! A whole clip in one go:
    //!
    //! ```no_run
    //! use wxasr::gguf::{Device, Engine, ModelSpec};
    //! # fn transcribe(samples_16k_f32: Vec<f32>) -> eyre::Result<()> {
    //! let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
    //! let engine = Engine::load(&spec, Device::Auto)?;
    //! let transcribed = engine
    //!     .transcribe_clip(samples_16k_f32)?
    //!     .wait()
    //!     .map_err(eyre::Report::msg)?;
    //! println!("{}", transcribed.text());
    //! # Ok(())
    //! # }
    //! ```
    pub use gguf_asr::*;
}

// The root is the unified async layer (`wxasr-async`).
pub use wxasr_async::{
    AsrBackend, AsrEvent, AsrEvents, AsrHandle, AsrSegment, AsrSession, AsrText, AsrWord, AudioIn,
    Config, policy, preprocess, start_with,
};

/// The GGUF backend of the unified layer. Models that stream natively
/// (Parakeet) do; the others get pseudo-streaming, so every model produces
/// the same events. Speaker diarization and a vocabulary are builder options.
///
/// ```no_run
/// use std::sync::Arc;
/// use wxasr::backend_gguf::{GgufBackend, PseudoOptions};
/// use wxasr::gguf::{Device, Engine, ModelSpec};
/// use wxasr::{AsrEvent, AudioIn, Config, start_with};
///
/// # async fn listen(pcm: &[i16]) -> eyre::Result<()> {
/// let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
/// let engine = Arc::new(Engine::load(&spec, Device::Auto)?);
/// let backend = GgufBackend::new(engine).with_pseudo_streaming(PseudoOptions::default());
///
/// let (asr, mut events) = start_with(Box::new(backend), Config::default(), AudioIn::MONO_16K);
/// asr.push(pcm); // synchronous, never drops audio; call it from the capture callback
/// asr.finish();
///
/// let mut transcript = String::new();
/// while let Some(event) = events.recv().await {
///     match event {
///         AsrEvent::Partial(text) => println!("… {}", text.content),
///         AsrEvent::Commit(text) | AsrEvent::End(text) => transcript.push_str(&text.content),
///     }
/// }
/// # Ok(())
/// # }
/// ```
///
/// Speaker labels: load a diarization model and switch it on with
/// `with_diarize`. Finalized text then carries `segments`, split by `speaker`.
///
/// ```no_run
/// use std::path::Path;
/// use std::sync::Arc;
/// use wxasr::backend_gguf::{DiarizeOptions, GgufBackend, PseudoOptions};
/// use wxasr::gguf::{Device, Engine, ModelSpec, SpeakerSplit};
///
/// # fn main() -> eyre::Result<()> {
/// let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
/// let engine = Arc::new(Engine::load_with_diarize(
///     &spec,
///     Device::Auto,
///     Some(Path::new("diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf")),
/// )?);
/// let backend = GgufBackend::new(engine)
///     .with_pseudo_streaming(PseudoOptions::default())
///     .with_diarize(DiarizeOptions::default())
///     .with_speaker_split(SpeakerSplit::Auto);
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "gguf")]
pub use wxasr_async::backend_gguf;

/// The backend for the WeChat IME `.xnet` model (`tiny` feature).
#[cfg(feature = "tiny")]
pub use wxasr_async::backend_wxasr;

/// Start a session on the WeChat IME `.xnet` model: `start_with` with
/// `backend_wxasr::WxasrBackend` and 16 kHz mono.
///
/// ```no_run
/// use std::sync::Arc;
/// use wxasr::{start, tiny::Model, AsrEvent, Config};
///
/// # async fn listen() {
/// let model: Arc<Model> = Model::load("model-dir").unwrap();
/// let (asr, mut events) = start(model, Config::default());
/// asr.push(&[0_i16; 320]); // 20 ms of 16 kHz mono
/// asr.finish();
/// while let Some(event) = events.recv().await {
///     match event {
///         AsrEvent::Partial(text) => println!("… {}", text.content),
///         AsrEvent::Commit(text) | AsrEvent::End(text) => println!("{}", text.content),
///     }
/// }
/// # }
/// ```
#[cfg(feature = "tiny")]
pub use wxasr_async::start;

#[cfg(test)]
mod tests {
    #[test]
    fn config_defaults_to_punct_rotation() {
        let cfg = super::Config::default();
        assert!(cfg.partial);
        assert_eq!(cfg.event_capacity, 64);
        assert!(matches!(
            cfg.rotate,
            super::policy::RotatePolicy::Punct {
                soft_ms: 10_000,
                hard_ms: 20_000
            }
        ));
    }

    #[cfg(feature = "gguf")]
    #[test]
    fn gguf_types_are_reachable_through_the_facade() {
        let _: Option<super::gguf::Device> = None;
        let _: Option<super::gguf::SpeakerSplit> = None;
        let _: Option<super::backend_gguf::GgufBackend> = None;
    }

    #[cfg(feature = "tiny")]
    #[test]
    fn tiny_types_are_reachable_through_the_facade() {
        let _: Option<super::tiny::Model> = None;
        let _: Option<super::backend_wxasr::WxasrBackend> = None;
    }

    #[cfg(feature = "provider")]
    #[test]
    fn provider_types_are_reachable_through_the_facade() {
        let _: Option<super::provider::Resampler> = None;
    }
}
