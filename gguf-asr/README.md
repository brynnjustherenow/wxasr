# gguf-asr

GGUF 语音识别的推理栈：灵感来源于 [Hex](https://github.com/anomalyco/hex)，在其
架构上重新实现并大幅扩展。底层是 transcribe.cpp（Vulkan / Metal / CPU），上面是
专用引擎线程、流式会话、离线整段转写、Silero VAD 与 Sortformer 说话人分离。

> 要带事件流的会话（`Partial` / `Commit` / `End`）、上下文轮换、音频采集，用
> 门面 crate [wxasr](../README.md)：`wxasr::gguf` 就是本 crate，
> `wxasr::backend_gguf` 把它接进统一异步层。本 crate 也可以单独用——只要一个
> 模型、一个引擎的时候更轻。

## 构建环境

要编译 transcribe.cpp 的 C++ 部分：需要 **CMake**；非 Apple 平台还需要
**Vulkan SDK**（`VULKAN_SDK`，MSVC 下另设 `LIB` / `INCLUDE`），Apple 平台用 Xcode
的 Metal 工具链。`Device::Auto` 下 GPU 不可用时回落到 CPU。

## 用法

整段转写（16 kHz 单声道 f32）：

```rust
use gguf_asr::{Device, Engine, ModelSpec};

let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
let engine = Engine::load(&spec, Device::Auto)?;

let transcribed = engine
    .transcribe_clip(samples_16k_f32)?
    .wait()
    .map_err(eyre::Report::msg)?;
println!("{}", transcribed.text());
```

原生流式（Parakeet 这类支持流式的模型）：边喂边取投机文本，最后用完整音频定稿。

```rust
use gguf_asr::ModelSpec;

let spec = ModelSpec::unified_english("parakeet-unified-en-0.6b-Q8_0.gguf");
let engine = Engine::load(&spec, Device::Auto)?;

let mut stream = engine.begin().expect("这个模型不能流式");
stream.feed(&pcm_16k_f32);                       // 任意大小的块
if let Some(partial) = stream.take_partial() {   // 投机文本，可能回改
    println!("{}", partial.stable);
}
let whole_clip = pcm_16k_f32.clone();             // 权威定稿用整段音频
let transcribed = engine
    .finish(Some(stream), whole_clip)?
    .wait()
    .map_err(eyre::Report::msg)?;
println!("{}", transcribed.text());
```

## 能力

- **引擎（`Engine`）**：`Arc` 跨会话、跨线程共享一个已加载模型；单推理线程、
  有序命令队列、前台 / 后台优先级、流式收尾超时回退整段、排队超时、GPU 健康检查
  与 CPU 回落。
- **流式会话（`StreamingSession`）**：push `i16`、事件回调，是统一异步层的适配点；
- **静音检测**：流式 Silero VAD（`SileroVad`，CPU 加载）；whisper 的防幻觉
  `speech_detector`。
- **说话人分离**：流式 `StreamingDiarizer`（独占实例、自己的线程，与 ASR 并行），
  离线 `Diarizer` 即将废弃、只作兜底；`SpeakerSplit` 决定定稿怎么按说话人切。
- **术语表**：按模型能力生效（`Engine::accepts_vocabulary`），不分家族。
- **加载前探测**：`gguf_meta` 只读 GGUF 头，毫秒级知道模型家族与是否自报流式。
- **模型**：已测试 Parakeet（原生流式，需 GPU）、Whisper、Qwen3-ASR；后两者没有
  原生流式，经统一层的伪流式获得完整事件行为。

## transcribe.cpp

依赖 crates.io 上的 `transcribe-cpp`（按平台开 `vulkan` / `metal`）。仓库自身构建
用的是 fork 分支
[`wxasr/main`](https://github.com/brynnjustherenow/transcribe.cpp/tree/wxasr/main)
（Android Vulkan 兼容 + shader 子集两个补丁）；要带上它们，在自己的工作区里
`[patch.crates-io]` 指过去，写法见[根 README](../README.md#the-transcribecpp-fork)。

## 测试

依赖真实模型的测试由 `GGUFASR_MODEL` / `GGUFASR_VAD_MODEL` /
`GGUFASR_DIARIZE_MODEL` 门控，未设则跳过。

详细 API 见 [docs/api/gguf-asr.md](../docs/api/gguf-asr.md)。

Apache License 2.0
