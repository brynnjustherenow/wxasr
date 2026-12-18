# project-a Agent Guide

离线 ASR 推理工作区(Windows,PowerShell):微信输入法 `.xnet` 模型的 Rust 推理、统一异步层、灵感来源于 Hex 并重新实现/大幅扩展的 GGUF 推理栈。五个 crate,全部发布到 crates.io:

- `wxasr/`:**对外门面**(crates.io 上的入口),自己没有类型,只做统一导出:根 =
  `wxasr-async` 的公开接口;子模块按 feature 分——`wxasr::gguf`(feature `gguf`,
  默认开)、`wxasr::provider`(`provider`,默认开)、`wxasr::tiny`(`tiny`,默认关)、
  `backend_gguf`(`gguf`)、`backend_wxasr`/`start`(`tiny`)。`async` 是关键字,统一
  异步层直接当根导出,不设 `r#async`。feature 只控制"转不转出":`wxasr-async` 本身
  无条件依赖 `wxasr-tiny`。
- `wxasr-tiny/`:`.xnet` 离线 ASR 推理库(2026-12-19 由 `wxasr` 改名,给门面让名;
  下游若按旧名依赖要跟着改)。thiserror 错误枚举(`Io/Model/Container/Audio`),公共 API 稳定。
- `wxasr-provider/`:音频采集抽象(cpal 实现),thiserror `Error` 枚举。
- `wxasr-async/`:统一异步 ASR 层——专用识别线程 + tokio mpsc 事件桥,自身不识别。后端实现
  `AsrBackend`/`AsrSession`/`AsrEvents` trait;`start_with` 是通用入口,`start` 保持 .xnet
  后端专用薄包装。第一个后端是 `backend_wxasr.rs`(RMS VAD、partial 节流、上下文轮换);gguf
  后端是 `backend_gguf.rs`(feature `gguf`),其流式说话人分离的状态机在子模块
  `backend_gguf/stream.rs`。
- `gguf-asr/`:灵感来源于 Hex(`G:\codes\rust\hex`,只读参考)、在其架构上
  重新实现并大幅扩展的 GGUF 推理栈(原名 hex-asr,2026-11-19 更名;许可
  注意事项见红线):engine(专用线程调度、有序命令、deadline、流失败整段回退)→ local_transcriber →
  gguf_session → transcribe-cpp(crates.io `=0.6.0` + `vulkan` feature,**无** Anomaly fork
  patch;fork 独有 API 一律剥除)。`session.rs` 是它对统一层契约的适配;
  `vad.rs` 是流式 Silero VAD 包装(`SileroVad`,供后端做静音 endpointing);
  `gguf_meta.rs` 只读 GGUF 头 KV(`GgufMeta`/`gguf_meta`,不加载权重,加载前
  可知模型家族与是否自报流式);`diarize.rs` 是独立 Sortformer 说话人分离
  (`Diarizer` 出 speaker turns,`assign_speakers` 按时间戳归并;说话人切分
  `SpeakerSplit`:`split_transcript` 整段切 / `resplit_mixed_segments` 混合段
  重切 / `resegment_by_speakers` 词级切行(纯文本,不碰模型)/
  `speaker_split_for(&GgufMeta)` 头部快猜,见「测试」节;离线 `Diarizer` 即将废弃);
  `diarize_stream.rs` 是流式 diarize(`StreamingDiarizer`:独占实例 + 自己的线程,
  transcribe.cpp 0.6 的 `DiarizeSession::stream`,`LowLatency`)。

## 红线

- `wxasr-async/src/policy.rs` 冻结:轮换行为零变化(用户拍板,默认策略已改
  为 `Punct{10s,20s}`,断言旧默认的存量测试 `default_is_auto_15s_20s` 已删)。冻结到
  文档注释也不动:它的模块文档里 `wxasr::Stream`(crate 改名后失效)与
  `crate::AsrEvent::Final`(事件 v2 起失效)两个链接是坏的,`cargo doc` 会告警;
  要修得用户点头。
- 事件枚举 v2(2026-11-18 拍板改名,一次性豁免"只增不破"):`AsrEvent` =
  `Partial`/`Commit`/`End`,**此后只增不破**;`AsrHandle`/`Config`/`start` 等
  其余公共接口只增不破;新代码与它们冲突时改新代码一侧。
- 兼容方向:gguf-asr 适配 wxasr-async 契约,不是反过来。
- wxasr-tiny 与 wxasr-provider 保留 thiserror 枚举(库 crate 的公共 API);换 eyre 会破坏
  调用方按变体 match 的能力,已明确决策不做。
- `G:\codes\rust\hex` 只读参考;从 Hex 复制/改写的代码,许可问题由用户承担。
- vendor 分支(fork `wxasr/main`)= 上游 release tag + 两个 fork 补丁,按上游自己的约定
  存放:`patches/ggml/0007-vulkan-shader-subset.patch`、`0008-vulkan-bda-device-proc-addr.patch`
  (清单在 `ggml/UPSTREAM`;`ggml/` 是生成树,**勿手改**)。跟上游 = 在新 tag 上重放这两个
  补丁(编号顺延,`git apply --check --directory=<stage>` 验证),再 bump submodule 指针和
  `=x.y.z` 版本锁(`gguf-asr/Cargo.toml` 三处);kukac 直接按分支消费,推送后那边要同步
  `cargo update`。
- 重定向丢弃输出一律 `/dev/null`,禁止 `>nul`(MSYS 会创建名为 `nul` 的普通文件)。
- workspace 已设 `resolver = "3"`(edition 2024 成员要求);profile 忽略 warning 是存量,不必处理。

## 错误处理

- `wxasr-async`、`gguf-asr`:eyre(0.6.x)。不用 color_eyre——都是库 crate,不装全局 handler。
- `wxasr-tiny`、`wxasr-provider`:thiserror 枚举;被上层 `?` 进 `eyre::Report` 时自动携带完整错误链。
- `wxasr`(门面):没有自己的错误类型,只转出。

## 构建环境(每条 cargo 前必设)

日常开发优先用根目录 `justfile`(`just --list`):`check`/`check-gguf`/`test-model`/
`live`/`live-gguf`——gguf 相关配方自带下面的四件套环境,不必手动设。

```powershell
$env:Path = "C:\Program Files\CMake\bin;$env:Path"
$env:VULKAN_SDK = "C:\VulkanSDK\1.4.363.0"
$env:LIB = "C:\VulkanSDK\1.4.363.0\Lib;$env:LIB"
$env:INCLUDE = "C:\VulkanSDK\1.4.363.0\Include;$env:INCLUDE"
```

- 漏 `LIB` 会 LNK1181(找不到 vulkan-1.lib)。装完工具链的已存进程拿不到机器环境变量,
  必须显式设。
- transcribe-cpp-sys 的 C++ 部分首次或依赖树变动后要编几分钟;长 cargo 命令 timeout
  ≥600000ms,或后台跑 + 输出重定向到日志文件再读(海量编译日志会堵 shell)。
- 并发 cargo 按构建锁串行,排队等待属正常,不要当成卡死。
- 测试 runner 无超时:挂起的测试会永久占构建锁。测试挂死时按命令行匹配杀进程树
  (powershell/cargo/rustup/`gguf_asr-*` 测试二进制)释放锁,修好再跑。

## 测试

- 依赖真实 GGUF 模型的测试用环境变量 `GGUFASR_MODEL` 门控,未设则 skip;
  Silero VAD 测试用 `GGUFASR_VAD_MODEL`(未设则用模型目录默认副本,缺文件
  skip,加载走 CPU 不需要 Vulkan);说话人分离测试用 `GGUFASR_DIARIZE_MODEL`
  (Sortformer diarize 模型,设了才装配进共享引擎,`engine.diarizes()` 为真)。
- 模型文件:项目自有副本在 `G:\env\model\asr\`(live_gguf 的默认目录,
  `GGUF_MODELS_DIR` 可覆盖),其中 `parakeet-unified-en-0.6b-Q8_0.gguf`(731MB,
  sha256 与 Hex 目录 pin 一致)是**唯一支持 native 流式 partial 的模型**(仅英语,
  需 GPU;whisper/qwen 无 native 流,经 gguf 后端的伪流式获得完整事件行为);
  `diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf`(133MB)是独立 diarize 模型
  (≤4 说话人,英语训练,live_gguf 自动检测);原始文件(用户经 Hex 应用下载,
  **勿动**)仍在 `C:\Users\Administrator\AppData\Local\hex\models\`:
  - `whisper-large-v3-turbo-Q8_0.gguf`(845MB)
  - `Qwen3-ASR-0.6B-Q8_0.gguf`(811MB)
  - `silero-vad-v6.2-F32.gguf`(1.2MB,VAD)
- 测试 wav fixtures:`wxasr-tiny\tests\data`;wxasr-async 集成测试用仓库内的 `.xnet` 模型。
  `wxasr-async\tests\data`(gitignore,本地生成)放 gguf 轮换端到端的 SAPI 英语
  wav + 参考文本,缺文件则该测试 skip;重新合成:
  `powershell Add-Type -AssemblyName System.Speech;` 后用
  `SpeechSynthesizer.SetOutputToWaveFile(路径, SpeechAudioFormatInfo(16000, Sixteen, Mono))`
  朗读多句英文,同文本写 `.txt`(12 句 ≈36s,Punct{10s,20s} 可切 2 段)。
  `gguf-asr\tests\data\sortformer-2spk-mix.wav`(384KB,取自上游
  handy-computer/transcribe.cpp `samples/`)是真实双说话人混音,门控
  diarize 切分转写的验收测试。
- 预期基线:wxasr-async lib / integration 全绿(无 feature 19+6;`--features gguf`
  lib 50,其中 backend_gguf 31 个 = 流式轮换 / 伪流式 / diarize 装配 19 个 +
  `backend_gguf/stream.rs` 的 12 个流式 diarize);
  gguf-asr lib 148 全绿(146 过 + 2 ignored 属存量;含 gguf_meta 4 个、
  diarize 37 个、diarize_stream 4 个、术语表 4 个);
  tests/model.rs 15 个(GGUFASR_MODEL/GGUFASR_DIARIZE_MODEL
  各自门控);gguf_backend 集成测试 10 个(GGUFASR_MODEL 按模型名各自
  激活,其余 skip);门面 `cargo test -p wxasr --all-features` 4 个单元
  测试 + 6 个 doctest(`--no-default-features` 1 + 1)。Vulkan 加载大模型
  要几十秒,timeout 放大。
- 说话人分离:Sortformer 出 speaker turns,库的归并契约是时间戳;qwen3-asr
  `max_timestamp_kind = NONE`(C++ `finalize_utterance` 恒单段 [0, 整段]),
  无从归并。定稿的说话人切分由 `SpeakerSplit` 控制(`Engine::transcribe_clip_turns`
  第三参):`Auto`(默认,引擎按 `finest_timestamps` 真值解析;加载前的
  头部快猜 = `speaker_split_for(&GgufMeta)`,无时间戳家族清单硬编码自
  transcribe-cpp 各 arch 的 capabilities.cpp)/`Pieces`(无时间戳模型整段
  切分转写 `split_transcript`:按 turns 切音频、切点吸附 ±250ms 最静 100ms
  窗、逐片转写,一次定稿多段多 speaker,分片失败整体降级)/`MixedSegments`
  (whisper/parakeet 保留自身分段与时间戳,仅区间内跨换人点的段经
  `resplit_mixed_segments` 切分重转写,片自带行优先、逐段降级)/`Off`(纯归并)。
  后端 builder:`GgufBackend::new(e).with_pseudo_streaming(..).with_diarize(..)
  .with_speaker_split(..)`——typestate(axum Router<S> 式),split 依赖
  diarize,`with_speaker_split` 只存在于 HasDiarize 状态,顺序错是编译
  错误;存量组合构造器全保留。引擎未装配 diarize 模型时 turns 恒空,
  split 无害无效。
- **流式 diarize(v1,2026-12-18 写完、19 日收尾,未提交)**:`with_diarize` 之后默认走流式。
  `gguf_asr::StreamingDiarizer` 独占一个 diarize 实例、在自己的线程上跑,与 ASR
  并行;diarize 水位线(`processed_ms`)落后音频 ≤1.06s,所以轮换后旧段进
  `StreamCommit`(`wxasr-async/src/backend_gguf/stream.rs`)的队列,**文本留在
  Partial 的前缀里**(板上不跳),水位线越过段尾才切出 `Commit`,随后板子只剩
  新段文本;`finish` 时 flush,排最后的段是 `End`。事件序仍是
  `(Partial* Commit)* End`,Commit 的 speaker 是终局的,没有新增事件。按引擎真值
  分三种(`Plan::for_model`):词级时间戳(parakeet)轮换时 `transcribe_clip_timed`,
  水位线后 `resegment_by_speakers` 纯文本切行;只有段级时间戳(whisper)轮换时
  同样先转写,水位线后 `resplit_with_turns` 重切;无时间戳(qwen)只能等,水位线后
  `transcribe_clip_turns(Pieces)`。流式起不来(无 GPU、模型不支持)或中途失败 →
  退回离线 `Diarizer`(文档标"即将废弃";`with_offline_diarize()` 是显式逃生口)。
  CPU 上该档约等于实时,`spawn` 直接拒绝。
  **与引擎的互斥是硬约束**:native 流开着时,`Command::Finish{stream: None}`(所有
  离线转写)和 `Command::Diarize` 都会打断它(`engine/streaming.rs` 的
  `drive_stream`,只有 `Foreground` 会排队)。所以轮换 = 关旧流 → 入队 → settle →
  开新流;stamp 时要回引擎的两种 plan(`Rows`/`Pieces`)只在会话自己没有 native 流
  时走流式(parakeet + `with_speaker_split(Pieces)` 退回离线并告警一次);diarize
  流死后 native 流会话等到下次轮换才用离线 diarize 兜底。`GgufStream` 从不在
  自己的流开着时给引擎发 job。
  另外两条容易踩的:diarize 的时间轴按样本数折算(逐块取整的毫秒会漂移);
  `resegment_by_speakers` 里 turn 之间的停顿不算换人——落在停顿里的词先看与哪条
  turn 重叠、否则归前面的说话人(parakeet 句尾带标点的 token 会一直延伸到停顿里,
  不这样处理每句末尾会多出一行无主文本、顶层 speaker 变 None)。
  实测(RX 6650 XT / Vulkan):`flush` 与同 preset 的离线 `run` 逐条相等;水位线
  滞后最大 1040ms;480ms 的 chunk 首个 1.4s(GPU 预热),之后平均 32–63ms;轮换 →
  Commit:parakeet 0.4–2.6s(含轮换时约 1s 的带时间戳转写),whisper 约 0.85s,
  qwen 0.5–1.5s;开流式 diarize 的 parakeet 会话切点与不开时相同,Partial 只多
  不少(切出 Commit 后板子刷新)。
  测试里 `Events`(`tests/gguf_backend.rs`)是手写的最小 `tracing::Subscriber`,
  用来从会话外面断言走的是流式、没有退回离线。v2(Commit 直接用 native 流的
  快照,省掉 parakeet 轮换时的离线转写)只有计划,见
  `docs/transcribe-cpp-0.6-upgrade-notes.md` 第十节(该文件在
  `.git/info/exclude` 里,只在本地)。
- **whisper "死等"已修复(2026-11-19 定案,根因是我们提取时的 bug)**:
  `speech_detector::loaded_session` 的 match scrutinee 里 `lock_model()`
  的临时守卫活到 match 结束,第二支条件 `None if lock_model().is_none()`
  同线程重锁同一 mutex → 自死锁;MODEL 为 None(我们不设 VAD 路径)时
  必进该支,whisper 首次转写(唯一走 `whisper_audio`→`speech_bounds`
  的架构)100% 挂死,表现与 GPU/驱动/fork/参数/模型文件全部无关
  (两天误排查的教训:挂点"随打印移动"其实是打印位置不同地包住同一行
  死锁;绕过包装层的探针从不挂;Hex 应用不触发是它的 MODEL 恒为
  Some,走第一支)。修复 = 锁一次、复用绑定。whisper 门控已全部解除,
  `just test-model whisper` 恢复验收(GPU 正常;CPU+whisper 撞引擎
  deadline 属设计内,伪流式测试自动 skip CPU)。诊断探针保留在
  tests/native_probe.rs(`GGUFASR_NATIVE_PROBE`/`GGUFASR_RAW_PROBE`/
  `GGUFASR_RAW_BISECT=threads|timestamps|doublewarm|full|caps`)。
- `just test-model` 一律 `--test-threads=1`:多个 36s 实时会话并行会争抢同一
  GPU 引擎,输家的流 decode 落后 → 0 partial(假失败,不是回归)。配方在
  `GGUFASR_DIARIZE_MODEL` 未设且项目自有的 Sortformer 副本在位时自动带上它
  (说话人分离与流式 diarize 的测试才跑)。parakeet 轮换测试的事件计数有竞速,
  以文本与 `Commit ≥ 2` 为准,不要拿它当硬基线。机制:native 流约每 1.06s 出一条
  Partial,`Punct{10s,20s}` 切在"流的第 10s 之后第一条带句末标点的 Partial"上,
  标点落地的相位差零点几秒,切点就差出一句(~3s)。第二刀早(~25.0s)→ 第三刀赶在
  喂音结束(+36.6s)前 → 3 段 Commit、尾段只剩静音、合法地没有 End(27 个
  Partial);第二刀晚(~25.2s,带 "gold." 的 Partial 要 +37.3s 才来)→ 2 段
  Commit + 带最后三句的 End(28 个 Partial)。e5a480d(不含流式 diarize)与之后
  的树各自两种都出过,两边的事件时间线逐条一致(±25ms 内),与 v1 无关。

## 发布到 crates.io

- 顺序(依赖先行):`wxasr-tiny` → `wxasr-provider` → `gguf-asr` → `wxasr-async` →
  `wxasr`。path 依赖都带 `version`,发布时 cargo 把 `{ path, version }` 改写成纯
  registry 依赖,所以上游必须已经在 registry 里;上游还没发时,下游的
  `cargo package` / `publish --dry-run` 报 no matching package 属预期。
- 本机 cargo 配置把 crates-io 替换成了镜像(`[source.crates-io] replace-with =
  "sjtu-sparse"`),`cargo publish` 必须显式 `--registry crates-io`,否则发布目标
  被解析成镜像源而报错。dry-run 会真下载上游 transcribe-cpp 0.6.0 的源码并编
  C++(几分钟):仓库的 `[patch.crates-io]` 只在工作区内生效、不随包发布,发布
  出去的包依赖的就是上游 crate。
- 本机直连 crates.io 不稳定(2026-12-19 发布时一度全部超时):上传与索引更新走本地
  代理,`--config 'http.proxy="http://127.0.0.1:7890"'`(只对该命令生效)。经代理时
  schannel 的吊销检查会间歇性失败(`CRYPT_E_REVOCATION_OFFLINE`),再加
  `--config http.check-revoke=false`。
- 镜像同步新版本有延迟(实测 5–10 分钟)。`cargo publish` 准备上传时会按 registry
  解析新清单里的**全部**依赖(含可选依赖),走的就是镜像:所以每发完一个 crate,
  先轮询镜像索引里它的条目(如
  `https://mirrors.sjtug.sjtu.edu.cn/crates.io-index/wx/as/wxasr-tiny`)返回 200,
  再发下一个。
- `--config 'paths=["G:/codes/rust/project-a/wxasr-tiny"]'` 让验证编译改用本地兄弟包
  (只对非可选依赖生效,绕不开上一条的等待;路径必须是 `G:/…` 形式,`/g/…` 会被
  解析成 `G:\g\…`)。不能用它绕开镜像:`--config` 里另定义一个指向官方索引的
  source 会报 already defined by `crates-io`,`replace-with` 指向不存在的名字直接
  报错,`[patch]` 在发布时被忽略。
- 网络抖动造成的失败可以重试:同一版本 crates.io 只收一次,重复上传会被拒绝,不会
  发两遍。`cargo publish` 非零退出后先查 `https://crates.io/api/v1/crates/<name>`
  再决定是否重试(上传成功但响应丢失的情况会被它识别出来)。
- 2026-12-19 首次发布:五个 crate 的 0.1.0(门面的验证用了 `paths` 覆盖;之后在
  仓库外用只依赖 `wxasr = "0.1"` 的新项目从 registry 解析编译过一遍)。
- 发布后验收:仓库外新建一个只依赖 `wxasr = "0.1"` 的项目(README 快速开始的调用
  原样抄进去)跑 `cargo check`。本机 cargo 在没有仓库配置的目录里会用内置的
  `bowel-mirror`(TUNA,本机 403),要显式指定镜像:
  `--config 'source.crates-io.replace-with="e2e"' --config
  'source.e2e.registry="sparse+https://mirrors.sjtug.sjtu.edu.cn/crates.io-index/"'`;
  它还忽略 `CARGO_TARGET_DIR`,临时项目的产物在
  `F:\RUST\.cargo\targets\<项目名>-<hash>\`。
- docs.rs:`wxasr-tiny` / `wxasr-provider` / `wxasr-async` 构建成功;`gguf-asr` 与
  门面 `wxasr` 构建失败——非 Apple 平台上它们带 `vulkan`,docs.rs 没有 Vulkan SDK
  (上游 `transcribe-cpp-sys` 在 docs.rs 是按默认 feature 编的,不含 vulkan)。只影响
  文档页面,不影响用户编译。**用户拍板(2026-12-19)不修**:宁可没有 docs.rs,也不为
  它把 Vulkan 做成 feature 或改动按平台选后端的依赖表。别再试:feature 不分平台,
  默认开启的 `vulkan` feature 会让 Apple 变成 metal + vulkan;同一个包起别名再依赖
  一次会被 cargo 拒(multiple times with different names,按整份清单检查,不分平台);
  依赖表的 cfg 里写 `feature = "..."` 不报错但永不成立。`backend_gguf` 的 rustdoc
  要本地 `cargo doc -p wxasr-async --features gguf` 才有。
- `cargo publish` 自带的验证只编 lib,**不编示例和测试**;dev-dependency 里只写
  `path`(没有 `version`)的依赖在发布的清单里被整个丢掉。两个后果:
  `wxasr-async` 的 dev-dependency `wxasr-provider` 带 `version`(示例 `live_gguf`
  要能在发布的包里编过);`wxasr-provider` 的 dev-dependency(`wxasr-tiny`、
  `wxasr-async`)只写 path——它与 `wxasr-async` 互为 dev 依赖,两边都带版本号就
  没法按顺序发布——所以依赖它们的 `desktop_txt` / `live_desktop` 不进包
  (`include` 只带 `examples/probe.rs`)。其余四个包的 `include` 也都显式列出:
  本地模型与测试音频(gitignore)永不进包。
- 发布前怎么验(2026-12-19 五个包都过):
  1. `cargo package --list` 看包内容;
  2. 叶子包(`wxasr-tiny`、`wxasr-provider`、`gguf-asr`)真实
     `cargo publish --dry-run --registry crates-io`;
  3. 五个包按发布形态各自 `cargo check --all-targets` 独立编过(把 `cargo package`
     的产物解包,或把 path 依赖改写成纯 version 后在新目录里编;会碰到下一条的
     rustup 问题)。
- 在主树之外跑 cargo(解包后的目录、worktree、对照实验)前先导出
  `RUSTUP_AUTO_INSTALL=0`、`RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-msvc`、
  `RUSTC=G:\env\rustup\toolchains\stable-x86_64-pc-windows-msvc\bin\rustc.exe`:
  hound(钉 1.40.0)、thiserror(钉 1.56.0)等依赖的发布包里带 `rust-toolchain.toml`,
  编到它们时 rustup 代理读到就自动装旧工具链(2026-12-19 装出过 1.40/1.56/1.83,
  已卸),随后报 `Unrecognized option: 'check-cfg'`。日志里出现
  `syncing channel updates` 就是在装,立刻停手并核对
  `G:\env\rustup\toolchains\` 仍只有原来的 4 项。
- crates.io 上的版本不可改:一个版本号只能发一次,发错只能 yank + bump。所以发
  之前把版本号、顺序和要发的提交(工作区干净、已推送)报给用户,拿到明确同意
  再执行;不跳过验证(`--no-verify` 只用于本地看包内容)。登录凭据在
  `F:\RUST\.cargo\credentials.toml`,不读、不贴进任何文档。

## 统一层契约摘要

- `AsrEvents::emit(&mut self, ev: AsrEvent) -> bool`:返回 `false` 表示消费端已关闭,
  后端停止后续计算、尽快收尾(再发也会被丢弃)。
- `AsrSession::push(&mut self, pcm: &[i16], out: &mut dyn AsrEvents)`:按
  `AudioIn` 所声明格式的 i16(交错,任意块大小);`finish` 定稿并结束
  (空文本不发事件)。
- `AsrBackend::open(&self, cfg: &Config, audio: AudioIn) -> eyre::Result<Box<dyn AsrSession>>`:
  在识别线程内调用;失败则会话立即结束,消费端看到空会话。
- 音频格式(`AudioIn { sample_rate, channels }`)由调用方在 `start_with` 声明,
  统一层不写死采样率:降混/重采样在各后端内部完成(`preprocess::InputConverter`,
  16 kHz 单声道直通)。后端专属配置走后端构造参数,不进 `Config`
  (`rotate`/`partial`/`partial_min_fresh` 两个后端都解释,`partial_min_fresh`
  仅 `backend_wxasr`;`event_capacity`/`thread_name` 属统一层)。
- 事件载荷 `AsrText`:`content` 唯一必填;`language`/`speaker`/`segments`/
  `words` 按模型能力填,不支持为 `None`/空(`backend_wxasr` 只填 `content`,
  gguf 后端直通富字段)。
- 事件模型 v2:会话中 `Partial`(投机中间结果,Commit/End 后从空开始);
  `Commit` = 一段定稿(稳定前缀提交 + 切断,由轮换产生,会话继续);
  `End` = 会话结束(finish/句柄全 drop)补定的最后一段,空文本不发、最多
  一个。完整转写 = 按序拼接所有 `Commit` 与 `End`;会话结束以通道关闭为准,
  `End` 不是关闭事件。事件序 `(Partial* Commit)* Partial* End?` → 通道关闭。
  两个后端都解释 `rotate`(`Never` 时 gguf 一次会话恰一个 `End`);gguf 后端
  的轮换 = 老流 finish 排空解码滞后 + 新流从零(native 流一次性),静音信号
  Silero VAD(缺省/失败退化能量门),`punct_ms` 取 committed 新增句末标点
  落地时刻(滞后 ≤~1s,切点 = 判定时刻,与 `backend_wxasr` 的 `rotate_at_punct` 不同)。
- gguf 伪流式(`GgufBackend::pseudo_streaming`/`with_pseudo(PseudoOptions)`):
  离线模型(whisper/qwen,无 native 流)的完整事件行为——`open` 见
  `engine.streams()` 为假且伪流式开启时走 `PseudoSession`(能真流式则自动
  升级,拿 parakeet 跑不退化)。增长缓冲 + 每 `partial_every_ms`(默认 2s)
  整段重转写 → 变化文本当 `Partial`(**允许整体回改**,契约内);轮换切段
  处整段权威转写 → `Commit`;`finish` → `End`。`punct_ms` 在最近一次转写
  文本上近似;全静音段跳过重转写;转写失败只 warn 一次(CPU+whisper 超引擎
  deadline 属设计内)。整段转写阻塞期间音频排队不丢;Commit/End 后向延迟 =
  段长/RTF(GPU 上 20s 段 ≈1s),`hard_ms` 即段缓冲上界。
- wxasr-async 的 `gguf` feature 启用 `backend_gguf`(gguf-asr 后端),编译需要
  CMake + Vulkan SDK 环境与 gguf-asr 相同。
- 术语表(`GgufBackend::with_vocabulary(terms)`,任意状态可叠加,空 = 不用):
  每个 gguf 会话开启时把术语(优先级序)经 `Engine::set_vocabulary` 交给引擎,
  进到底层每次 run/stream 的 `RunOptions::vocabulary`。**按模型能力适配、
  不分家族**:生效与否以 `Engine::accepts_vocabulary()` 为准(底层
  `Feature::Vocabulary`,加载后读一次),不支持的模型忽略并告警;术语怎么用
  (提示词 / 重打分)由模型自己决定,wxasr-async 侧不写任何家族分支。已开的流保留
  开始时的术语,变更在该流结束后生效(不打断流:`drive_stream`/`drive_yielding`
  延后处理);GPU 失败换 CPU 重载时术语保留(存在 `ModelSpec.vocabulary`)。
  入库 trim、去空、去含 NUL 的项(底层是 C 字符串,容不下会让每次 run 报错)。
  注意(transcribe.cpp 0.5.2 起):parakeet 只在离线 run 里应用术语(phrase
  boosting),原生流式的 `stream_begin` 忽略术语并打 WARN——`accepts_vocabulary()`
  仍为 true,流式下不生效是上游行为;旧 vendor 分支那条未合并的流式 tree
  decoder 已随升级弃用(纯上游 v0.4.1 的 parakeet 本就不读术语)。
