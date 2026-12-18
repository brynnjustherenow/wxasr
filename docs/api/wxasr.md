# wxasr — 对外门面

一个依赖拿到整个家族:根导出统一异步层([wxasr-async](wxasr-async.md)),其余
crate 各占一个子模块,按 feature 开启。 crates.io 上的入口是它;每个子 crate
也都单独发布。

```toml
wxasr = "0.1"                                        # gguf + provider
wxasr = { version = "0.1", features = ["tiny"] }     # 再加 .xnet 后端
wxasr = { version = "0.1", default-features = false } # 不编任何原生代码
```

## 布局

| 路径 | feature(默认) | 来自 | 内容 |
| --- | --- | --- | --- |
| `wxasr::*`(根) | — | `wxasr-async` | `AsrEvent` / `AsrText` / `AudioIn` / `Config` / `AsrHandle` / `AsrBackend` / `AsrSession` / `AsrEvents` / `start_with` / `policy` / `preprocess` |
| `wxasr::backend_gguf` | `gguf`(开) | `wxasr-async` | `GgufBackend` 及其 builder 选项(`PseudoOptions` / `DiarizeOptions`) |
| `wxasr::gguf` | `gguf`(开) | `gguf-asr` | `Engine` / `ModelSpec` / `Device` / `Transcript` / `SileroVad` / `SpeakerSplit` / `StreamingDiarizer` / `gguf_meta` … |
| `wxasr::provider` | `provider`(开) | `wxasr-provider` | `AudioSource` / `Microphone` / `DesktopAudio` / `Capture` / `Resampler` |
| `wxasr::backend_wxasr`、`wxasr::start` | `tiny`(关) | `wxasr-async` | `.xnet` 后端;`start` 是它的捷径 |
| `wxasr::tiny` | `tiny`(关) | `wxasr-tiny` | `Model` / `Stream` / `Fbank` / `xnet` |

`async` 是关键字,所以统一异步层直接作为根导出,不设 `wxasr::r#async`。各子模块
保持原名原样(`pub use` 整个 crate),因此 `gguf` 与 `provider` 里同名的
`Resampler` 不会在根上相撞。`tiny` 关闭时 `.xnet` 那部分不出现在门面的公开
路径里(`wxasr-async` 本身仍依赖 `wxasr-tiny`,只是不再转出)。

## 用法

```rust
use std::sync::Arc;
use wxasr::backend_gguf::{GgufBackend, PseudoOptions};
use wxasr::gguf::{Device, Engine, ModelSpec};
use wxasr::{AsrEvent, AudioIn, Config, start_with};

let spec = ModelSpec::new("Qwen3-ASR-0.6B-Q8_0.gguf");
let engine = Arc::new(Engine::load(&spec, Device::Auto)?);
let backend = GgufBackend::new(engine).with_pseudo_streaming(PseudoOptions::default());
let (asr, mut events) = start_with(Box::new(backend), Config::default(), AudioIn::MONO_16K);
```

事件模型、后端细节与各模块 API 见其余各篇;门面自身没有新类型,只是转出。
它的 crate 文档(`docs.rs/wxasr`)里的示例都参与 doctest。

## 自己写后端

实现 `wxasr::{AsrBackend, AsrSession}`,交给 `start_with`——不需要任何 feature:

```rust
use wxasr::{AsrBackend, AsrEvent, AsrEvents, AsrSession, AudioIn, Config, start_with};

struct MyBackend;

impl AsrBackend for MyBackend {
    fn open(&self, _cfg: &Config, audio: AudioIn) -> eyre::Result<Box<dyn AsrSession>> {
        // audio 是调用方声明的格式;在这里建会话。失败 = 空会话(通道直接关闭)
        unimplemented!()
    }
}

impl AsrSession for MyBackend {
    fn push(&mut self, pcm: &[i16], out: &mut dyn AsrEvents) {
        // 喂一块 PCM;发 AsrEvent::Partial。out.emit 返回 false = 消费端已关闭,尽快收尾
        unimplemented!()
    }
    fn finish(&mut self, out: &mut dyn AsrEvents) {
        // 定稿最后一段:AsrEvent::End(空文本不发)
        unimplemented!()
    }
}
```

## 发布

五个 crate 都发到 crates.io,依赖顺序:`wxasr-tiny` → `wxasr-provider` →
`gguf-asr` → `wxasr-async` → `wxasr`(门面的路径依赖在发布时被改写成 registry
依赖,前四个必须先在)。`gguf-asr` 依赖的是 crates.io 上游的 `transcribe-cpp`,
仓库自己的 `[patch.crates-io]` 不随包发布。

`cargo publish` 只验证 lib 能编过,不编示例和测试。完整的流程、各包 `include`
的取舍与验证办法见仓库根目录 `AGENTS.md` 的「发布到 crates.io」。
