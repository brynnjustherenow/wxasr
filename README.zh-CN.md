# wxasr

[![crates.io](https://img.shields.io/crates/v/wxasr.svg)](https://crates.io/crates/wxasr)
[![docs.rs](https://docs.rs/wxasr)](https://docs.rs/wxasr)
[![license](https://img.shields.io/crates/l/wxasr.svg)](LICENSE)

[English](README.md)

Rust 离线语音识别:基于transcribe-cpp——该fork实现了shader裁剪和麒麟芯片上的适配
[transcribe.cpp](https://github.com/brynnjustherenow/transcribe.cpp/tree/wxasr/main)
(Whisper、Qwen3-ASR、Parakeet 等,Vulkan 或 Metal),另外有rust实现的微信输入法 `.xnet` 模型cpu推理后端。
  该项目旨在为transcribe-cpp的底层能力做工程化包装:为不支持流式的模型实现了伪流式、语音活动检测、说话人分离、数小时音频下依然有界的上下文（提供了几种策略以供选择）、带超时与回退的专用推理线程,以及简单实现的桌面\麦克风的音频采集。

## 安装

```toml
[dependencies]
wxasr = "0.1"
```

| Feature | 默认 | 带来 | 需要 |
|---|---|---|---|
| `gguf` | 开 | `wxasr::gguf`、`wxasr::backend_gguf` | CMake;非 Apple 平台还需要 Vulkan SDK(`VULKAN_SDK`,MSVC 下另设 `LIB` / `INCLUDE`) |
| `provider` | 开 | `wxasr::provider` | — |
| `tiny` | 关 | `wxasr::tiny`、`wxasr::backend_wxasr`、`wxasr::start` | — |

```toml
wxasr = { version = "0.1", features = ["tiny"] }        # 加上 .xnet 后端
wxasr = { version = "0.1", default-features = false }   # 完全不编原生代码
```

Apple 平台上 `gguf` 用 Xcode 的 Metal 工具链,不用 Vulkan。

## 快速开始

构建一个gguf后端，wxasr会在后台启动专属推理线程:通过mpsc push 16 kHz 单声道 `i16`,
推理结果同样通过channel返回。

```rust
use std::sync::Arc;
use wxasr::backend_gguf::{GgufBackend, PseudoOptions};
use wxasr::gguf::{Device, Engine, ModelSpec};
use wxasr::{AsrEvent, AudioIn, Config, start_with};

let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
let engine = Arc::new(Engine::load(&spec, Device::Auto)?);
let backend = GgufBackend::new(engine).with_pseudo_streaming(PseudoOptions::default());

let (asr, mut events) = start_with(Box::new(backend), Config::default(), AudioIn::MONO_16K);
asr.push(&pcm_i16);   // 同步、不丢音频
asr.finish();         // 结束会话

let mut transcript = String::new();
while let Some(event) = events.recv().await {
    match event {
        AsrEvent::Partial(text) => println!("… {}", text.content), // 实时,可能回改
        AsrEvent::Commit(text) | AsrEvent::End(text) => transcript.push_str(&text.content),
    }
}
```

整段转写,不开会话:

```rust
use wxasr::gguf::{Device, Engine, ModelSpec};

let engine = Engine::load(&ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf"), Device::Auto)?;
let transcribed = engine
    .transcribe_clip(samples_16k_f32)?
    .wait()
    .map_err(eyre::Report::msg)?;
println!("{}", transcribed.text());
```

麦克风或桌面音频(`DesktopAudio` 的调用方式相同):

```rust
use std::sync::Arc;
use wxasr::provider::{AudioSource, Microphone};

let (tx, rx) = std::sync::mpsc::channel();
let mut capture = Microphone::new().start(None, Arc::new(move |pcm: &[i16]| {
    let _ = tx.send(pcm.to_vec()); // 在音频线程上执行:尽快返回
}))?;
// 把 rx 转给 asr.push(..),然后:
capture.stop();
```

说话人标签:通过`with_diarize`方法加载一个 diarize 模型并打开。定稿文本会带上
`segments`,按 `speaker`分段，详细类型参见下文。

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

微信输入法 `.xnet` 模型(`tiny` feature):

```rust
use wxasr::{start, tiny::Model, AsrEvent, Config};

let model = Model::load("model-dir")?; // 目录里放 .xnet 文件和 dict.decoder.utf8.txt
let (asr, mut events) = start(model, Config::default());
```

## 事件

| 事件 | 含义 |
|---|---|
| `Partial` | 当前段的实时文本;投机结果,可能回改 |
| `Commit` | 一段定稿,由上下文轮换产生;会话继续 |
| `End` | 会话结束时的最后一段;空文本不发,最多一个 |

事件序是 `(Partial* Commit)* Partial* End?`,然后通道关闭——会话结束以通道关闭
为准,不是 `End`。完整转写 = 按序拼接所有 `Commit` 与 `End`。启用流式 diarize 时（在支持的硬件上默认）,commit会从partial中间截断。

## 你能得到什么

- **一套异步接口接所有后端** —— `AsrBackend` / `AsrSession` 就是全部契约;自己写的
  后端经 `start_with` 接入,共享线程、通道与事件流。
- **伪流式** —— Whisper、Qwen3-ASR 没有原生流式;对增长窗口重解码,发出与流式
  模型相同的 partial / commit 事件。Parakeet 走原生流式。
- **上下文轮换** —— 长会话由 `RotatePolicy` 切段(尾随静音、句末标点、硬上限),
  数小时音频下内存与延迟依然有界。
- **VAD** —— 流式 Silero VAD 做静音判定;模型缺失或运行失败时退化为能量门。
- **说话人分离** —— Sortformer(≤4 人)在独立线程上运行;按词级时间戳
  对转写整段切分与混合段重切,说话人 id 整个会话稳定。
- **稳健的引擎** —— 单推理线程、有序命令队列、前台/后台优先级、流式收尾超时
  回退整段、排队超时、GPU 健康检查与 CPU 回落。
- **跨平台 GPU** —— Windows / Linux / Android 用 Vulkan,macOS / iOS 用 Metal,
  按目标自动选择。
- **音频采集** —— 麦克风与桌面回环(cpal),统一输出 16 kHz 单声道 `i16`。

## Crates

`wxasr` 是统一导出;每个部分也都单独发布。

| Crate | 职责 |
|---|---|
| `wxasr` | 统一重导出:root为统一异步层;`gguf`、`provider`、`tiny` 是按 feature 开启的子模块 |
| `wxasr-async` | 统一异步层:`AsrBackend` / `AsrSession`、事件、轮换策略 |
| `gguf-asr` | GGUF 推理栈:引擎线程、流式会话、离线整段、VAD、说话人分离 |
| `wxasr-provider` | 音频采集:麦克风、桌面回环 |
| `wxasr-tiny` | `.xnet` 模型的纯 Rust 推理 |

## 模型

本库不附带、也不指向任何模型下载。已测试的 GGUF 模型:

| 模型 | 用途 |
|---|---|
| `parakeet-unified-en-0.6b-Q8_0` | 英语,原生流式(需 GPU) |
| `whisper-large-v3-turbo-Q8_0` | 多语言,伪流式 |
| `Qwen3-ASR-0.6B-Q8_0` | 多语言(中文强),伪流式 |
| `silero-vad-v6.2-F32` | VAD |
| `diar_streaming_sortformer_4spk-v2.1-Q8_0` | 说话人分离(≤4 人) |

`.xnet` 后端需要微信输入法离线语音包(一个 `.xnet` 文件与
`dict.decoder.utf8.txt` 放同一目录),请自行获取。

## transcribe.cpp 分支

仓库构建时用的是 transcribe.cpp 的一个分支
[`wxasr/main`](https://github.com/brynnjustherenow/transcribe.cpp/tree/wxasr/main):
跟随上游,并带上实机需要的修复:

- **Android Vulkan 兼容** —— `vkGetBufferDeviceAddress` 改经设备 proc address
  解析,驱动不支持时关闭 buffer device address(华为麒麟 / Maleoon GPU 原先
  会崩溃)。
- **shader 子集** —— `-DGGML_VULKAN_SHADER_TYPES` / `-DGGML_VULKAN_MUL_MAT_ID`
  只编实际用到的量化类型(嵌入 SPIR-V 约 44 MB → 9 MB)。

发布到 crates.io 的 crate 依赖的是上游在 crates.io 上的版本,不带分支也能构建。
如需要fork的特性,在工作区里使用 patch:

```toml
[patch.crates-io]
transcribe-cpp     = { git = "https://github.com/brynnjustherenow/transcribe.cpp", branch = "wxasr/main" }
transcribe-cpp-sys = { git = "https://github.com/brynnjustherenow/transcribe.cpp", branch = "wxasr/main" }
```

## 致谢与许可

- `gguf-asr` 的架构受 [Hex](https://github.com/anomalyco/hex) 推理栈启发,
  独立重新实现并进行了扩展。
- `.xnet` 的容器格式、特征参数与流式策略参考了
  [J3n5en/voicekey](https://github.com/J3n5en/voicekey) 中 `wtlocal` 的行为;
  该项目无开源许可,未复用其任何代码。
- 本仓库代码 Apache-2.0;transcribe.cpp 与各模型遵循各自许可。
