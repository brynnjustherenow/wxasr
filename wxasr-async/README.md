# wxasr-async

流式 ASR 的统一异步层：一个专用识别线程驱动后端会话（中间结果节流、上下文
轮换、定稿），tokio mpsc 桥接事件，async 侧只做分发。自带两个后端：
`backend_wxasr`（微信输入法 `.xnet` 模型，底层是 [wxasr-tiny](../wxasr-tiny)，
默认）与 `backend_gguf`（GGUF 模型，底层是 [gguf-asr](../gguf-asr)，`gguf`
feature）；其他后端实现 `AsrBackend` / `AsrSession` 后经 `start_with` 接入，
共享同一套线程 / 通道桥与事件流。

> 通常直接用门面 crate [wxasr](../README.md) 就够了：它的根就是这个 crate 的
> 公开接口。

## 事件模型

| 事件 | 含义 |
|---|---|
| `Partial` | 当前段的中间结果；投机，可回改，只做显示 |
| `Commit` | 一段定稿——由上下文轮换产生，**会话继续**（空文本不发） |
| `End` | 会话结束（`finish` 或句柄全部 drop）时补定的最后一段；空文本不发，最多一个 |

事件序：`(Partial* Commit)* Partial* End?` → 通道关闭。完整转写 = 按顺序拼接
所有 `Commit` 与 `End`。会话结束以**通道关闭**（`recv` 返回 `None`）为准，
`End` 不是关闭事件。

事件载荷是 `AsrText`：`content` 之外还有 `language`（模型自报的语言）、
`speaker` / `segments`（说话人归属）、`words`（词级时间戳），按模型能力填充，
不支持为 `None` / 空——`backend_wxasr` 只填 `content`。

## 用法

`.xnet` 模型，开箱即用：

```rust
use wxasr_async::{start, AsrEvent, Config};

let model = wxasr_tiny::Model::load("model")?;      // Arc<Model>
let (handle, mut rx) = start(model, Config::default());

handle.push(&pcm);    // 采集回调里调用：同步、非阻塞、不丢音频
handle.finish();      // 结束识别

let mut transcript = String::new();
while let Some(ev) = rx.recv().await {
    match ev {
        AsrEvent::Partial(t) => { /* 当前段边说边显（t.content） */ }
        AsrEvent::Commit(t) | AsrEvent::End(t) => transcript.push_str(&t.content),
    }
}
// 通道关闭 = 会话结束，transcript 即完整转写
```

任何后端都经 `start_with(backend, cfg, audio)` 启动，事件流不变。
`audio: AudioIn { sample_rate, channels }` 声明调用方的音频格式（16 kHz 单声道
直通）：统一层不写死采样率，降混 / 重采样在各后端内部完成。后端专属配置放后端
自身的构造参数，不进 `Config`。

内置两个后端：

- `backend_wxasr`（默认，`start` 即它）：微信输入法 `.xnet` 模型；只填
  `content`；多段 `Commit` 上下文轮换。
- `backend_gguf`（`gguf` feature，需 CMake + Vulkan SDK / Xcode）：GGUF 推理栈
  （Whisper、Qwen3-ASR、Parakeet 等，Vulkan GPU 优先，Apple 上 Metal）。事件语义
  相同：能原生流式的模型走真流式，不能的（Whisper / Qwen）经伪流式补全；富字段
  直通（`language` / `segments` / `words` / `speaker`），可选说话人分离与术语表。

```rust
use std::sync::Arc;
use wxasr_async::backend_gguf::{GgufBackend, PseudoOptions};
use wxasr_async::{start_with, AudioIn, Config};

let spec = gguf_asr::ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
let engine = Arc::new(gguf_asr::Engine::load(&spec, gguf_asr::Device::Auto)?);
let backend = GgufBackend::new(engine).with_pseudo_streaming(PseudoOptions::default());
let (handle, mut rx) = start_with(Box::new(backend), Config::default(), AudioIn::MONO_16K);
```

## 配置

`rotate` / `partial` 由两个内置后端各自解释，`partial_min_fresh` 仅
`backend_wxasr`；`event_capacity` / `thread_name` 属统一层，与后端无关：

```rust
Config {
    rotate: RotatePolicy::Punct { soft_ms: 10_000, hard_ms: 20_000 }, // 上下文轮换策略（默认）
    partial: true,          // 是否产生中间结果
    partial_min_fresh: 30,  // 中间结果最小新增帧数（10ms/帧；仅 backend_wxasr）
    event_capacity: 64,     // 事件通道容量
    ..Default::default()
}
```

## 上下文轮换

后端的会话状态（`backend_wxasr` 是 `wxasr_tiny::Stream` 的特征帧缓冲，约
16KB/s，与已定稿 token；`backend_gguf` 是模型的流式上下文与增长缓冲）随会话时长
增长，长会话会持续挤压内存并拖慢中间结果。后端按策略在合适的时机定稿当前段、
发出一个 `Commit` 并接续。每次 `Commit` 后 `Partial` 从空开始；完整转写 =
顺序拼接所有 `Commit` 与 `End`。

- `Auto { soft_ms, hard_ms }`：软上限到达后于下一次 ≥500ms 静音处轮换；硬上限
  到达则说话中也强制轮换。
- `Punct { soft_ms, hard_ms }`（默认 10s/20s）：标点触发——软上限到达后，出现
  下一个已定稿标点即轮换。标点是模型自己的断句信号，`Commit` 以 `。，？` 等
  收尾，适合「一句一行」的上屏（无特殊需求推荐使用这个）。
- `Never`：永不轮换，状态随会话线性增长（`backend_gguf` 一次会话恰一个 `End`）。
- `Custom(Arc<dyn Fn(&RotateCtx) -> bool>)`：自定义判定，依据为自上次轮换以来的
  音频毫秒数、尾部连续静音毫秒数、最近定稿标点的位置。

静音信号与标点时刻各后端自己取：`backend_wxasr` 用内置 VAD 与已定稿标点的
位置；`backend_gguf` 用 Silero VAD（缺省或失败时退化为能量门），标点取 committed
文本新增句末标点落地的时刻（比音频里的真实句界滞后约 1s，切点 = 判定时刻）。

## 静音检测（`backend_wxasr` 内置 VAD）

- 判定用 25ms 子块 RMS **峰值**：语音有音节起伏、平稳底噪没有，因此能区分
  「软语音 vs 响底噪」（实测 TTS 底噪 RMS≈633、软语音均值仅 2 倍于底噪，均值
  判定会误判，峰值判定不会）。
- 噪声底非对称跟踪：静音段快速下跟、极慢上漂，杜绝被软语音棘轮式抬高的
  恶性循环。
- 注意：噪声底初值取自首个块——若用户开口极快，请先喂一小段环境音再开始正式
  采集。
- VAD 不直接面向用户，它为轮换策略提供静音信号。

## 线程模型

```
采集回调(同步) ──std mpsc(无界)──▶ 识别线程(后端会话) ──tokio mpsc(有界)──▶ async 消费
```

识别线程默认名 `wxasr-<uuidv7>`，可用 `Config::thread_name` 显式命名（如
"wxasr-desktop"）；线程随 `finish()` 或所有句柄 drop 而退出；消费端提前关闭时
识别线程停止驱动、直接丢弃会话（不定稿）。async 执行器不被阻塞：
`backend_wxasr` 的前向计算在它自己的线程池里（≤4 线程），`backend_gguf` 的在
gguf-asr 引擎的专用线程上。

## 测试

```powershell
cargo test            # 集成测试需要真实模型（WXASR_MODEL）与 ../wxasr-tiny/tests/data 音频，缺失自动跳过
cargo test --features gguf   # 另含 backend_gguf；真模型测试由 GGUFASR_MODEL 等环境变量门控
```

Apache License 2.0
