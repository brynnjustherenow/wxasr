# wxasr

[![crates.io](https://img.shields.io/crates/v/wxasr.svg)](https://crates.io/crates/wxasr)
[![docs.rs](https://docs.rs/wxasr)](https://docs.rs/wxasr)
[![license](https://img.shields.io/crates/l/wxasr.svg)](LICENSE)

[简体中文](README.zh-CN.md)

Offline speech recognition for Rust, built on transcribe.cpp — the fork adds
shader pruning and support for Kirin chips —
[transcribe.cpp](https://github.com/brynnjustherenow/transcribe.cpp/tree/wxasr/main)
(Whisper, Qwen3-ASR, Parakeet, … on Vulkan or Metal), plus a pure-Rust CPU
backend for the WeChat IME `.xnet` model.
The project wraps transcribe.cpp's low-level capabilities for real use:
pseudo-streaming for models that cannot stream, voice activity detection,
speaker diarization, a context that stays bounded over hours of audio (several
rotation policies to choose from), a dedicated inference thread with timeouts
and fallbacks, and a simple desktop / microphone capture layer.

## Install

```toml
[dependencies]
wxasr = "0.1"
```

| Feature | Default | Brings | Needs |
|---|---|---|---|
| `gguf` | on | `wxasr::gguf`, `wxasr::backend_gguf` | CMake; off Apple platforms the Vulkan SDK (`VULKAN_SDK`, plus `LIB` / `INCLUDE` pointing into it on MSVC) |
| `provider` | on | `wxasr::provider` | — |
| `tiny` | off | `wxasr::tiny`, `wxasr::backend_wxasr`, `wxasr::start` | — |

```toml
wxasr = { version = "0.1", features = ["tiny"] }        # add the .xnet backend
wxasr = { version = "0.1", default-features = false }   # no native build at all
```

On Apple platforms the `gguf` feature uses Xcode's Metal toolchain instead of
Vulkan.

## Quick start

Build a GGUF backend and wxasr starts a dedicated inference thread in the
background: you push 16 kHz mono `i16` through an mpsc channel, and the results
come back through a channel as well.

```rust
use std::sync::Arc;
use wxasr::backend_gguf::{GgufBackend, PseudoOptions};
use wxasr::gguf::{Device, Engine, ModelSpec};
use wxasr::{AsrEvent, AudioIn, Config, start_with};

let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
let engine = Arc::new(Engine::load(&spec, Device::Auto)?);
let backend = GgufBackend::new(engine).with_pseudo_streaming(PseudoOptions::default());

let (asr, mut events) = start_with(Box::new(backend), Config::default(), AudioIn::MONO_16K);
asr.push(&pcm_i16);   // synchronous, never drops audio
asr.finish();         // end the session

let mut transcript = String::new();
while let Some(event) = events.recv().await {
    match event {
        AsrEvent::Partial(text) => println!("… {}", text.content), // live, may change
        AsrEvent::Commit(text) | AsrEvent::End(text) => transcript.push_str(&text.content),
    }
}
```

A whole clip, no session:

```rust
use wxasr::gguf::{Device, Engine, ModelSpec};

let engine = Engine::load(&ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf"), Device::Auto)?;
let transcribed = engine
    .transcribe_clip(samples_16k_f32)?
    .wait()
    .map_err(eyre::Report::msg)?;
println!("{}", transcribed.text());
```

Microphone or desktop audio (`DesktopAudio` is the same call):

```rust
use std::sync::Arc;
use wxasr::provider::{AudioSource, Microphone};

let (tx, rx) = std::sync::mpsc::channel();
let mut capture = Microphone::new().start(None, Arc::new(move |pcm: &[i16]| {
    let _ = tx.send(pcm.to_vec()); // runs on the audio thread: keep it short
}))?;
// forward rx to asr.push(..), then:
capture.stop();
```

Speaker labels: load a diarization model and switch it on with `with_diarize`.
Finalized text then carries `segments`, split by `speaker`; see below for the
types.

```rust
use std::path::Path;
use wxasr::backend_gguf::{DiarizeOptions, GgufBackend, PseudoOptions};
use wxasr::gguf::{Device, Engine, ModelSpec, SpeakerSplit};

let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
let engine = Arc::new(Engine::load_with_diarize(
    &spec,
    Device::Auto,
    Some(Path::new("diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf")),
)?);
let backend = GgufBackend::new(engine)
    .with_pseudo_streaming(PseudoOptions::default())
    .with_diarize(DiarizeOptions::default())
    .with_speaker_split(SpeakerSplit::Auto);
```

The WeChat IME `.xnet` model (`tiny` feature):

```rust
use wxasr::{start, tiny::Model, AsrEvent, Config};

let model = Model::load("model-dir")?; // a .xnet file and dict.decoder.utf8.txt
let (asr, mut events) = start(model, Config::default());
```

## Events

| Event | Meaning |
|---|---|
| `Partial` | live text of the current segment; speculative, may be revised |
| `Commit` | a finalized segment, produced by a context rotation; the session continues |
| `End` | the last segment, when the session ends; omitted when empty, at most one |

The sequence is `(Partial* Commit)* Partial* End?`, then the channel closes —
that, not `End`, marks the end of the session. The full transcript is every
`Commit` and `End` in order. With streaming diarization on (the default on
supported hardware), a `Commit` is cut out of the middle of the `Partial`.

## What you get

- **One async interface for every backend** — `AsrBackend` / `AsrSession` is
  the whole contract; any backend you write plugs into `start_with` and
  shares the thread, the channel and the event stream.
- **Pseudo-streaming** — Whisper and Qwen3-ASR have no native streaming; they
  are re-decoded over a growing window and emit the same partial / commit
  events as a streaming model. Parakeet streams natively.
- **Context rotation** — long sessions are cut into segments by a
  `RotatePolicy` (trailing silence, sentence-final punctuation, hard length
  cap), so memory and latency stay bounded over hours of audio.
- **VAD** — streaming Silero VAD for silence endpointing, with an energy gate
  when the model is missing or fails.
- **Speaker diarization** — Sortformer (up to 4 speakers) runs in its own
  thread; transcripts are split and re-split by speaker
  using word timestamps, and speaker ids stay stable for the whole session.
- **A robust engine** — one inference thread, an ordered command queue,
  foreground vs. background priority, a stream-finish deadline that falls
  back to the whole clip, queue deadlines, GPU health checks with CPU recovery.
- **Cross-platform GPU** — Vulkan on Windows / Linux / Android, Metal on
  macOS / iOS, chosen per target.
- **Audio capture** — microphone and desktop loopback (cpal) as 16 kHz mono
  `i16`.

## Crates

`wxasr` is the unified export; each part is published on its own too.

| Crate | Role |
|---|---|
| `wxasr` | unified re-exports: its root is the unified async layer; `gguf`, `provider`, `tiny` are modules behind features |
| `wxasr-async` | the unified async layer: `AsrBackend` / `AsrSession`, events, rotation policy |
| `gguf-asr` | the GGUF stack: engine thread, streaming session, offline clips, VAD, diarization |
| `wxasr-provider` | audio capture: microphone, desktop loopback |
| `wxasr-tiny` | the `.xnet` model's inference, pure Rust |

## Models

No models are bundled or linked. Tested GGUF models:

| Model | Use |
|---|---|
| `parakeet-unified-en-0.6b-Q8_0` | English, native streaming (GPU) |
| `whisper-large-v3-turbo-Q8_0` | multilingual, pseudo-streaming |
| `Qwen3-ASR-0.6B-Q8_0` | multilingual (strong Chinese), pseudo-streaming |
| `silero-vad-v6.2-F32` | VAD |
| `diar_streaming_sortformer_4spk-v2.1-Q8_0` | speaker diarization (≤ 4 speakers) |

The `.xnet` backend needs the WeChat IME offline voice pack (a `.xnet` file
and `dict.decoder.utf8.txt` in one directory), which you must obtain yourself.

## The transcribe.cpp fork

The repository builds against a fork of transcribe.cpp,
[`wxasr/main`](https://github.com/brynnjustherenow/transcribe.cpp/tree/wxasr/main),
that tracks upstream with fixes needed in the field:

- **Android Vulkan compatibility** — `vkGetBufferDeviceAddress` is resolved
  through the device proc address, and buffer device address is disabled when
  the driver lacks it (Huawei Kirin / Maleoon GPUs crashed otherwise).
- **Shader subset** — `-DGGML_VULKAN_SHADER_TYPES` / `-DGGML_VULKAN_MUL_MAT_ID`
  build only the quantization types you ship (embedded SPIR-V ~44 MB → ~9 MB).

The published crates depend on upstream's crates.io release, so they build
without the fork. If you need the fork's features, patch it into your
workspace:

```toml
[patch.crates-io]
transcribe-cpp     = { git = "https://github.com/brynnjustherenow/transcribe.cpp", branch = "wxasr/main" }
transcribe-cpp-sys = { git = "https://github.com/brynnjustherenow/transcribe.cpp", branch = "wxasr/main" }
```

## Acknowledgements & license

- `gguf-asr`'s architecture is inspired by [Hex](https://github.com/anomalyco/hex)'s
  inference stack, independently reimplemented and extended.
- The `.xnet` container format, features and streaming strategy follow the
  behaviour of `wtlocal` in [J3n5en/voicekey](https://github.com/J3n5en/voicekey);
  no code was reused (that project has no license).
- Code in this repository: Apache-2.0. transcribe.cpp and the models keep
  their own licenses.
