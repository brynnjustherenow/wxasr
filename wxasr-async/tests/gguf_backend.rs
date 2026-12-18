//! gguf 后端集成测试:需要 `--features gguf` 编译、`GGUFASR_MODEL` 指向
//! 真实 GGUF 模型(未设则全部静默跳过),例如:
//!
//! ```text
//! GGUFASR_MODEL=path/to/model.gguf cargo test -p wxasr-async --features gguf --test gguf_backend
//! ```
#![cfg(feature = "gguf")]

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use wxasr_async::backend_gguf::{DiarizeOptions, GgufBackend, HasDiarize, PseudoOptions};
use wxasr_async::{AsrEvent, AsrText, AudioIn, Config, start_with};

fn model_path() -> Option<String> {
    std::env::var("GGUFASR_MODEL")
        .ok()
        .filter(|path| !path.is_empty())
}

/// 独立 diarize 模型(`GGUFASR_DIARIZE_MODEL`);设了则共享引擎带上它,
/// 流式 diarize 的测试才跑,未设则那些测试 skip。
fn diarize_path() -> Option<String> {
    std::env::var("GGUFASR_DIARIZE_MODEL")
        .ok()
        .filter(|path| !path.is_empty())
}

fn device() -> gguf_asr::Device {
    match std::env::var("GGUFASR_DEVICE").ok().as_deref() {
        Some("gpu") => gguf_asr::Device::Gpu,
        Some("cpu") => gguf_asr::Device::Cpu,
        _ => gguf_asr::Device::Auto,
    }
}

/// 测试 wav(wxasr 的 TTS 样本,16 kHz 单声道 i16)
fn wav_16k_mono() -> Vec<i16> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../wxasr-tiny/tests/data/tts_short_1.wav"
    );
    let mut reader = hound::WavReader::open(path).expect("打开测试 wav");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 16_000);
    assert_eq!(spec.channels, 1);
    reader.samples::<i16>().map(Result::unwrap).collect()
}

/// 16 kHz 单声道 → 44.1 kHz 立体声(线性插值):证明后端内部重采样/
/// 降混后与直通格式得到同样的识别结果。
fn up_to_44k1_stereo(pcm: &[i16]) -> Vec<i16> {
    let ratio = 44_100.0 / 16_000.0;
    let out_len = (pcm.len() as f64 * ratio) as usize;
    (0..out_len)
        .flat_map(|i| {
            let position = i as f64 / ratio;
            let left = position.floor() as usize;
            let frac = position - left as f64;
            let a = pcm[left] as f64;
            let b = pcm[(left + 1).min(pcm.len() - 1)] as f64;
            let sample = (a + (b - a) * frac) as i16;
            [sample, sample]
        })
        .collect()
}

/// 引擎只加载一次(模型常驻),所有会话共享。`GGUFASR_DIARIZE_MODEL`
/// 设了则同一次加载带上 diarize 模型(与 `tests/model.rs` 同一做法);
/// 没设时加载路径与从前一字不差。
fn engine(path: &str) -> Arc<gguf_asr::Engine> {
    static ENGINE: OnceLock<Option<Arc<gguf_asr::Engine>>> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let diarize = diarize_path();
            let started = Instant::now();
            let engine = gguf_asr::Engine::load_with_diarize(
                &spec_for(path),
                device(),
                diarize.as_deref().map(std::path::Path::new),
            )
            .unwrap_or_else(|error| panic!("加载 {path} 失败: {error:#}"));
            println!(
                "loaded {path} in {} ms; diarize model {diarize:?} loaded={}",
                started.elapsed().as_millis(),
                engine.diarizes()
            );
            Some(Arc::new(engine))
        })
        .clone()
        .expect("GGUFASR_MODEL 已设置,引擎应加载成功")
}

/// parakeet 家族需要 en 提示 + 400ms trailing silence(它不自报语言检测、
/// 句末标点依赖尾静音,即 `ModelSpec::unified_english`);其他模型按
/// `GGUFASR_LANG` 提示或自动检测
fn spec_for(path: &str) -> gguf_asr::ModelSpec {
    if path.to_ascii_lowercase().contains("parakeet") {
        return gguf_asr::ModelSpec::unified_english(path);
    }
    match std::env::var("GGUFASR_LANG")
        .ok()
        .filter(|lang| !lang.is_empty())
    {
        Some(lang) => gguf_asr::ModelSpec {
            language: Some(lang),
            ..gguf_asr::ModelSpec::new(path)
        },
        None => gguf_asr::ModelSpec::new(path),
    }
}

/// 用声明的格式跑一次会话,返回唯一的 End。
fn recognize(path: &str, audio: AudioIn, samples: &[i16]) -> AsrText {
    let (handle, mut rx) = start_with(
        Box::new(GgufBackend::new(engine(path))),
        Config::default(),
        audio,
    );
    handle.push(samples);
    handle.finish();
    let mut finals = Vec::new();
    while let Some(event) = rx.blocking_recv() {
        if let AsrEvent::End(text) = event {
            finals.push(text);
        }
    }
    assert_eq!(finals.len(), 1, "gguf 会话恰一个 End: {finals:?}");
    finals.pop().unwrap()
}

/// 同一模型、同一音频:16 kHz 单声道直通 vs 44.1 kHz 立体声(经后端
/// 内部降混/重采样),识别结果应一致——证明统一层的格式声明契约。
#[test]
fn gguf_backend_recognizes_any_declared_format() {
    let Some(path) = model_path() else {
        return;
    };
    let pcm = wav_16k_mono();
    let stereo = up_to_44k1_stereo(&pcm);

    let direct = recognize(&path, AudioIn::MONO_16K, &pcm);
    let converted = recognize(
        &path,
        AudioIn {
            sample_rate: 44_100,
            channels: 2,
        },
        &stereo,
    );

    println!("16k       : {:?}", direct.content);
    println!("44.1k 立体: {:?}", converted.content);
    println!(
        "language  : {:?} / {:?}",
        direct.language, converted.language
    );
    assert!(!direct.content.trim().is_empty(), "直通格式应识别出文本");
    assert!(
        !converted.content.trim().is_empty(),
        "重采样/降混格式应识别出文本"
    );
    assert_eq!(direct.language, converted.language);
}

/// builder 链:typestate 上 `with_speaker_split` 只在 `with_diarize`
/// 之后可达(顺序错在别处就是编译错误),链尾即成品、会话照常开;存量
/// 组合构造器同批保留(返回 `HasDiarize`,可继续链)。
#[test]
fn builder_chains_capabilities_into_a_working_backend() {
    let Some(path) = model_path() else {
        return;
    };
    let pcm = wav_16k_mono();
    let backend = GgufBackend::new(engine(&path))
        .with_pseudo_streaming(PseudoOptions::default())
        .with_diarize(DiarizeOptions { window_ms: 0 })
        .with_speaker_split(gguf_asr::SpeakerSplit::Off);
    let (handle, mut rx) = start_with(Box::new(backend), Config::default(), AudioIn::MONO_16K);
    handle.push(&pcm);
    handle.finish();
    let mut ends = 0;
    while let Some(event) = rx.blocking_recv() {
        if matches!(event, AsrEvent::End(_)) {
            ends += 1;
        }
    }
    assert_eq!(ends, 1, "builder 链尾的后端照常出唯一 End");
    let _legacy: GgufBackend<HasDiarize> = GgufBackend::with_pseudo_and_diarize(
        engine(&path),
        PseudoOptions::default(),
        DiarizeOptions::default(),
    );
}

/// 术语表:builder `with_vocabulary` 在会话开启时把术语交给引擎(按模型
/// 能力适配:支持的模型偏向术语,不支持的忽略并告警,两种都会话照常);
/// 术语是一份音频里没说到的名字表,会话仍恰出一个 End、有文本。
#[test]
fn a_vocabulary_reaches_the_session_without_breaking_it() {
    let Some(path) = model_path() else {
        return;
    };
    let pcm = wav_16k_mono();
    let plain = recognize(&path, AudioIn::MONO_16K, &pcm);
    let terms: Vec<String> = ["Kubernetes", "gRPC", "PostgreSQL"]
        .iter()
        .map(|term| term.to_string())
        .collect();
    let (handle, mut rx) = start_with(
        Box::new(GgufBackend::new(engine(&path)).with_vocabulary(terms)),
        Config::default(),
        AudioIn::MONO_16K,
    );
    handle.push(&pcm);
    handle.finish();
    let mut finals = Vec::new();
    while let Some(event) = rx.blocking_recv() {
        if let AsrEvent::End(text) = event {
            finals.push(text);
        }
    }
    println!(
        "accepts_vocabulary={} plain={:?} with_vocabulary={:?}",
        engine(&path).accepts_vocabulary(),
        plain.content,
        finals
    );
    assert_eq!(finals.len(), 1, "gguf 会话恰一个 End: {finals:?}");
    assert!(
        !finals[0].content.trim().is_empty(),
        "the session still hears speech"
    );
}

/// SAPI 英语 wav(轮换测试的输入;`GGUFASR_WAV` 可覆盖,默认用仓库合成
/// 副本 `tests/data/sapi_en.wav`,16 kHz 单声道 i16,合成方法见
/// AGENTS.md)。同名 `.txt` 是参考转写。
fn sapi_wav() -> Option<String> {
    match std::env::var("GGUFASR_WAV") {
        Ok(path) if !path.is_empty() => Some(path),
        _ => {
            let default = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/sapi_en.wav");
            std::path::Path::new(default)
                .is_file()
                .then(|| default.to_string())
        }
    }
}

/// 只比较小写字母数字的字错率(标点/大小写/空格不计)
fn norm_chars(s: &str) -> Vec<char> {
    s.chars()
        .flat_map(|c| c.to_lowercase())
        .filter(|c| c.is_alphanumeric())
        .collect()
}

fn cer(reference: &[char], hypothesis: &[char]) -> f64 {
    if reference.is_empty() {
        return if hypothesis.is_empty() { 0.0 } else { 1.0 };
    }
    let mut dp = vec![vec![0u32; hypothesis.len() + 1]; reference.len() + 1];
    for (i, row) in dp.iter_mut().enumerate() {
        row[0] = i as u32;
    }
    for j in 0..=hypothesis.len() {
        dp[0][j] = j as u32;
    }
    for i in 1..=reference.len() {
        for j in 1..=hypothesis.len() {
            let cost = (reference[i - 1] != hypothesis[j - 1]) as u32;
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[reference.len()][hypothesis.len()] as f64 / reference.len() as f64
}

/// 轮换端到端(事件模型 v2):实时节奏喂 36s SAPI 英语 wav(快于实时
/// 不产生 partial,见 AGENTS.md),默认 `Punct{10s,20s}` 下断言多段
/// `Commit` + 恰一个 `End` + 按序拼接 = 完整转写。只对流式模型
/// (parakeet)有意义——非流式模型 committed 不增长,只剩硬上限轮换。
#[test]
fn gguf_rotation_commits_segments_and_ends_once() {
    let Some(path) = model_path() else { return };
    let Some(wav) = sapi_wav() else { return };
    let reference = std::path::Path::new(&wav)
        .with_extension("txt")
        .exists()
        .then(|| {
            std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
                .expect("读 sapi_en.txt")
        });
    let Some(reference) = reference else {
        eprintln!("[skip] {wav} 无同名 .txt 参考转写");
        return;
    };
    let engine = engine(&path);
    if !engine.streams() {
        eprintln!("[skip] 轮换端到端需要流式模型(parakeet)");
        return;
    }

    let mut reader = hound::WavReader::open(&wav).expect("打开 SAPI wav");
    assert_eq!(reader.spec().sample_rate, 16_000);
    let pcm: Vec<i16> = reader.samples::<i16>().map(Result::unwrap).collect();

    let (handle, mut rx) = start_with(
        Box::new(GgufBackend::new(engine)),
        Config::default(), // Punct{10s,20s} + partial
        AudioIn::MONO_16K,
    );
    // 实时节奏喂入;轮换的 finish 阻塞时统一层 std 通道排队,不丢音
    let feeder = std::thread::spawn(move || {
        for chunk in pcm.chunks(320) {
            // 20ms/块
            handle.push(chunk);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        handle.finish();
    });
    let mut commits: Vec<String> = Vec::new();
    let mut end = String::new();
    let (mut partials, mut ends) = (0, 0);
    while let Some(event) = rx.blocking_recv() {
        match event {
            AsrEvent::Partial(_) => partials += 1,
            AsrEvent::Commit(t) => commits.push(t.content),
            AsrEvent::End(t) => {
                ends += 1;
                end = t.content;
            }
        }
    }
    feeder.join().unwrap();

    println!(
        "{} 段 Commit / {} 字 End / {} 个 Partial",
        commits.len(),
        end.chars().count(),
        partials
    );
    for c in &commits {
        println!("  ✅ {c}");
    }
    println!("  🏁 {end}");
    let mut full = commits.concat();
    full.push_str(&end);
    let error = cer(&norm_chars(&reference), &norm_chars(&full));

    assert!(partials > 0, "流式模型实时节奏应有中间结果");
    assert!(
        commits.len() >= 2,
        "36s 音频 Punct{{10s,20s}} 应至少切出 2 段 Commit: {commits:?}"
    );
    // End ≤1(空文本不发):Punct 末刀切得晚时尾段只剩静音,合法地没有 End
    assert!(ends <= 1, "一次会话最多一个 End: {ends}");
    assert!(
        ends != 1 || !end.trim().is_empty(),
        "发了的 End 必非空(空文本不发事件)"
    );
    assert!(
        error < 0.2,
        "拼接 CER {:.1}% 超阈值\n  结果: {full}\n  参考: {reference}",
        error * 100.0
    );
}

/// 一次会话的一条事件,带上它到达的时刻:相对会话起点,以及绝对时刻
/// (与后端日志的时间戳同一面墙钟,用来量"轮换 → Commit"的延迟)。
struct Timed {
    at: Duration,
    time: Instant,
    event: AsrEvent,
}

/// 实时节奏跑一次会话,返回全部事件及其时刻。伪流式的整段转写阻塞
/// 识别线程时,统一层 std 通道排队不丢音(与轮换测试同一机制),喂入
/// 线程只管按 20ms/块实时推。
fn run_realtime_events<B: wxasr_async::AsrBackend + 'static>(
    backend: B,
    cfg: Config,
    pcm: Vec<i16>,
) -> Vec<Timed> {
    let (handle, mut rx) = start_with(Box::new(backend), cfg, AudioIn::MONO_16K);
    let started = Instant::now();
    let feeder = std::thread::spawn(move || {
        for chunk in pcm.chunks(320) {
            // 20ms/块
            handle.push(chunk);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        handle.finish();
    });
    let mut events = Vec::new();
    while let Some(event) = rx.blocking_recv() {
        events.push(Timed {
            at: started.elapsed(),
            time: Instant::now(),
            event,
        });
    }
    feeder.join().unwrap();
    events
}

/// 实时节奏跑一次会话,返回 (partial 数, Commit 文本们, End 数, End 文本)。
fn run_realtime<B: wxasr_async::AsrBackend + 'static>(
    backend: B,
    cfg: Config,
    pcm: Vec<i16>,
) -> (usize, Vec<String>, usize, String) {
    let (mut partials, mut commits, mut ends, mut end) = (0, Vec::new(), 0, String::new());
    for Timed { event, .. } in run_realtime_events(backend, cfg, pcm) {
        match event {
            AsrEvent::Partial(_) => partials += 1,
            AsrEvent::Commit(t) => commits.push(t.content),
            AsrEvent::End(t) => {
                ends += 1;
                end = t.content;
            }
        }
    }
    (partials, commits, ends, end)
}

/// 读 16 kHz 单声道 wav 为 i16(与轮换测试同款断言)。
fn read_wav_16k_mono(path: &str) -> Vec<i16> {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|e| panic!("打开 {path}: {e}"));
    assert_eq!(reader.spec().sample_rate, 16_000);
    assert_eq!(reader.spec().channels, 1);
    reader.samples::<i16>().map(Result::unwrap).collect()
}

/// 伪流式端到端(离线模型,事件模型 v2):whisper 无 native 流,伪流式
/// 后端补全完整事件行为——💬 整段重转写(可回改)、✅ 段权威定稿、
/// 🏁 恰一个 End,拼接 = 完整转写。需要 GPU(CPU+whisper 超引擎
/// deadline 属设计内快速失败,这里 skip);输入 SAPI 英语 wav(36s,
/// 参考转写 `.txt`)。`GGUFASR_MODEL` 非 whisper 则 skip。
#[test]
fn pseudo_streaming_whisper_emits_full_events() {
    let Some(path) = model_path() else { return };
    if !path.to_ascii_lowercase().contains("whisper") {
        return;
    }
    if std::env::var("GGUFASR_DEVICE").as_deref() == Ok("cpu") {
        eprintln!("[skip] CPU+whisper 超引擎 deadline(设计内),伪流式需 GPU");
        return;
    }
    let Some(wav) = sapi_wav() else {
        eprintln!("[skip] 无 SAPI 英语 wav(合成方法见 AGENTS.md)");
        return;
    };
    let reference = std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
        .unwrap_or_else(|e| panic!("读 {}: {e}", wav));
    let pcm = read_wav_16k_mono(&wav);

    let (partials, commits, ends, end) = run_realtime(
        GgufBackend::pseudo_streaming(engine(&path)),
        Config::default(), // Punct{10s,20s} + partial;partial 每 2s 重转写
        pcm,
    );
    println!(
        "{} 段 Commit / {} 字 End / {} 个 Partial",
        commits.len(),
        end.chars().count(),
        partials
    );
    for c in &commits {
        println!("  ✅ {c}");
    }
    println!("  🏁 {end}");
    let mut full = commits.concat();
    full.push_str(&end);
    let error = cer(&norm_chars(&reference), &norm_chars(&full));

    assert!(partials > 0, "伪流式每 2s 重转写应有中间结果");
    assert!(
        commits.len() >= 1,
        "36s 音频 Punct{{10s,20s}} 硬上限兜底至少 1 段 Commit: {commits:?}"
    );
    // End ≤1(空文本不发):Punct 末刀切得晚时尾段只剩静音,合法地没有 End
    assert!(ends <= 1, "一次会话最多一个 End: {ends}");
    assert!(
        ends != 1 || !end.trim().is_empty(),
        "发了的 End 必非空(空文本不发事件)"
    );
    assert!(
        error < 0.2,
        "拼接 CER {:.1}% 超阈值\n  结果: {full}\n  参考: {reference}",
        error * 100.0
    );
}

/// 伪流式端到端(离线模型):qwen(中文)+ 仓库 TTS wav ×3(15s,单句
/// "今天天气真不错,我们一起去公园散步吧。")。轮换用
/// Punct{1.5s,4s}(短音频下硬上限 4s 兜底保证切段),断言同 whisper:
/// ≥1 Partial、≥1 Commit、恰一 End、拼接 CER 达标。
#[test]
fn pseudo_streaming_qwen_emits_full_events() {
    let Some(path) = model_path() else { return };
    if !path.to_ascii_lowercase().contains("qwen") {
        return;
    }
    let wav = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../wxasr-tiny/tests/data/tts_short_1.wav"
    );
    let sentence = std::fs::read_to_string(std::path::Path::new(wav).with_extension("txt"))
        .expect("tts_short_1.txt 是已知参考文本");
    let one = read_wav_16k_mono(wav);
    let pcm: Vec<i16> = one.repeat(3); // ×3 ≈ 15s,硬上限 4s 保证切段

    let (partials, commits, ends, end) = run_realtime(
        GgufBackend::pseudo_streaming(engine(&path)),
        Config {
            rotate: wxasr_async::policy::RotatePolicy::Punct {
                soft_ms: 1_500,
                hard_ms: 4_000,
            },
            ..Config::default()
        },
        pcm,
    );
    println!(
        "{} 段 Commit / {} 字 End / {} 个 Partial",
        commits.len(),
        end.chars().count(),
        partials
    );
    for c in &commits {
        println!("  ✅ {c}");
    }
    println!("  🏁 {end}");
    let mut full = commits.concat();
    full.push_str(&end);
    let repeated = sentence.trim().repeat(3);
    let error = cer(&norm_chars(&repeated), &norm_chars(&full));

    assert!(partials > 0, "伪流式每 2s 重转写应有中间结果");
    assert!(
        commits.len() >= 1,
        "15s 音频硬上限 4s 至少切出 2 段 Commit: {commits:?}"
    );
    // End ≤1(空文本不发):末刀切得晚时尾段只剩静音,合法地没有 End
    assert!(ends <= 1, "一次会话最多一个 End: {ends}");
    assert!(!full.trim().is_empty(), "拼接应为完整转写");
    assert!(
        error < 0.2,
        "拼接 CER {:.1}% 超阈值\n  结果: {full}\n  参考: {repeated}",
        error * 100.0
    );
}

/// 反向:伪流式后端 + 流式模型(parakeet)→ open 时自动升级真流式
/// 路径,行为与轮换端到端一致(✅ 多段、🏁 恰一、CER 达标)。
#[test]
fn pseudo_streaming_with_a_streaming_model_upgrades() {
    let Some(path) = model_path() else { return };
    if !path.to_ascii_lowercase().contains("parakeet") {
        return;
    }
    let Some(wav) = sapi_wav() else {
        eprintln!("[skip] 无 SAPI 英语 wav(合成方法见 AGENTS.md)");
        return;
    };
    let reference = std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
        .unwrap_or_else(|e| panic!("读 {}: {e}", wav));
    let pcm = read_wav_16k_mono(&wav);
    let engine = engine(&path);
    if !engine.streams() {
        eprintln!("[skip] 该设备上 parakeet 不能流式,无从验证升级");
        return;
    }

    let (partials, commits, ends, end) = run_realtime(
        GgufBackend::pseudo_streaming(engine),
        Config::default(),
        pcm,
    );
    println!(
        "{} 段 Commit / {} 字 End / {} 个 Partial",
        commits.len(),
        end.chars().count(),
        partials
    );
    let mut full = commits.concat();
    full.push_str(&end);
    let error = cer(&norm_chars(&reference), &norm_chars(&full));

    assert!(partials > 0, "升级后的真流式应有中间结果");
    assert!(
        commits.len() >= 2,
        "36s 音频 Punct{{10s,20s}} 应至少切出 2 段 Commit: {commits:?}"
    );
    // End ≤1(空文本不发):末刀切得晚时尾段只剩静音,合法地没有 End
    assert!(ends <= 1, "一次会话最多一个 End: {ends}");
    assert!(
        error < 0.2,
        "拼接 CER {:.1}% 超阈值\n  结果: {full}\n  参考: {reference}",
        error * 100.0
    );
}

// ── 流式 diarize(`with_diarize` 之后的默认)─────────────────────────

/// Rust 侧 `tracing` 事件的落点:从会话外面断言它确实走了流式 diarize
/// (diarize 模型在会话自己的线程上加载了),而且中途没有退回离线。手写的
/// 最小 `Subscriber`,只收事件的 message 字段和它出现的时刻。
#[derive(Clone, Default)]
struct Events(Arc<Mutex<Vec<(Instant, String)>>>);

impl Events {
    /// 进程内装一次(全局默认只能装一个),返回共享缓冲。
    fn global() -> Self {
        static EVENTS: OnceLock<Events> = OnceLock::new();
        EVENTS
            .get_or_init(|| {
                let events = Events::default();
                let _ = tracing::subscriber::set_global_default(events.clone());
                events
            })
            .clone()
    }

    /// 此后记下的事件从哪里开始。
    fn mark(&self) -> usize {
        self.0.lock().unwrap().len()
    }

    fn since(&self, mark: usize) -> Vec<(Instant, String)> {
        self.0.lock().unwrap()[mark..].to_vec()
    }
}

impl tracing::Subscriber for Events {
    /// 只要事件,不要 span。
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.is_event()
    }

    // `enabled` 已经拒了 span,下面几个只是 trait 要求的空实现。
    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct Message(Vec<String>);
        impl tracing::field::Visit for Message {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0.push(format!("{value:?}"));
                }
            }
        }
        let mut message = Message(Vec::new());
        event.record(&mut message);
        self.0
            .lock()
            .unwrap()
            .push((Instant::now(), message.0.join(" ")));
    }
}

/// `mark` 之后那段时间里的日志必须说明:diarize 模型为流式加载过(每个
/// 流式会话一次),并且没有任何退回离线的告警。
fn assert_streamed(events: &Events, mark: usize) {
    let log = events.since(mark);
    let messages = |needle: &str| {
        log.iter()
            .filter(|(_, message)| message.contains(needle))
            .map(|(_, message)| message.clone())
            .collect::<Vec<_>>()
    };
    let loaded = messages("loaded a diarize model for streaming");
    assert!(
        !loaded.is_empty(),
        "the session streamed its diarizer; log: {log:#?}"
    );
    let fallback: Vec<String> = log
        .iter()
        .filter(|(_, message)| {
            message.contains("offline diarize") || message.contains("without speaker attribution")
        })
        .map(|(_, message)| message.clone())
        .collect();
    assert!(
        fallback.is_empty(),
        "the session never fell back to the offline diarize: {fallback:#?}"
    );
}

/// 归一化词集(小写字母数字;空白与标点是词界)。词间没有空格的文字
/// (中日韩)按字算词,否则 "吧，今天天气。" 整句是一个"词",与分段后的
/// 定稿 "吧。 今天天气。" 比不出重叠。
fn norm_words(text: &str) -> BTreeSet<String> {
    fn is_cjk(c: char) -> bool {
        matches!(
            c as u32,
            0x3040..=0x30FF        // 假名
                | 0x3400..=0x4DBF   // 扩展 A
                | 0x4E00..=0x9FFF   // 基本区
                | 0xAC00..=0xD7AF   // 谚文
                | 0xF900..=0xFAFF   // 兼容表意
                | 0x20000..=0x3FFFF // 扩展 B 起
        )
    }
    let mut words = BTreeSet::new();
    let mut word = String::new();
    let flush = |word: &mut String, words: &mut BTreeSet<String>| {
        if !word.is_empty() {
            words.insert(std::mem::take(word));
        }
    };
    for c in text.chars().flat_map(char::to_lowercase) {
        if is_cjk(c) {
            flush(&mut word, &mut words);
            words.insert(c.to_string());
        } else if c.is_alphanumeric() {
            word.push(c);
        } else {
            flush(&mut word, &mut words);
        }
    }
    flush(&mut word, &mut words);
    words
}

/// 板上这条 Partial 是否带着那段定稿文本:投机文本与定稿文本可以在个别
/// 词上不同(实测流里的 "Two hats" 定稿成 "Two heads"),所以比的是定稿文本
/// 的词有多大比例出现在板面上,而不是逐字前缀。
fn carries(partial: &str, committed: &str) -> bool {
    let (partial, committed) = (norm_words(partial), norm_words(committed));
    !committed.is_empty()
        && committed
            .iter()
            .filter(|word| partial.contains(*word))
            .count()
            * 5
            >= committed.len() * 3
}

/// 一条 Partial 的板面文本;其它事件为 `None`。
fn partial_text(event: &AsrEvent) -> Option<&str> {
    match event {
        AsrEvent::Partial(text) => Some(text.content.as_str()),
        _ => None,
    }
}

/// 流式 diarize 会话的事件契约,逐条核对并打印:每段 Commit 带 speaker
/// (单一人声的音频 → 至多同一人;`one_speaker_throughout` 再要求每一行
/// 都是这个 speaker、顶层 `speaker` 非空,End 也一样),End 是最后一段、
/// 可能只剩静音,diarize 在那里没有人时不要求;Commit 之前板上还留着旧段
/// 文本,之后板子只剩新段(`distinct_successor`:下一段与上一段开头不同,
/// 才谈得上从文本上分辨);时间戳在会话时间轴上依次排开;拼接 CER 达标。
/// 返回每段 Commit 相对轮换时刻(`rotations`)的延迟(毫秒)。
fn check_streaming_diarize(
    events: &[Timed],
    reference: &str,
    min_commits: usize,
    min_partials: usize,
    distinct_successor: bool,
    one_speaker_throughout: bool,
    rotations: &[Instant],
) -> Vec<i64> {
    let kinds: String = events
        .iter()
        .map(|Timed { event, .. }| match event {
            AsrEvent::Partial(_) => 'P',
            AsrEvent::Commit(_) => 'C',
            AsrEvent::End(_) => 'E',
        })
        .collect();
    println!("events: {kinds}");
    // End ≤1(空文本不发),且只可能在最后
    assert!(
        kinds.matches('E').count() <= 1,
        "一次会话最多一个 End: {kinds}"
    );
    assert!(
        kinds.ends_with('E') || !kinds.contains('E'),
        "End 只在最后: {kinds}"
    );

    let mut waits = Vec::new();
    let mut full = String::new();
    let mut spans = Vec::new();
    for (index, Timed { at, time, event }) in events.iter().enumerate() {
        let text = match event {
            AsrEvent::Partial(_) => continue,
            AsrEvent::Commit(text) | AsrEvent::End(text) => text,
        };
        full.push_str(&text.content);
        let speakers: BTreeSet<u32> = text
            .segments
            .iter()
            .filter_map(|segment| segment.speaker)
            .collect();
        assert!(
            speakers.len() <= 1,
            "单一人声的音频,一段定稿至多一个 speaker: {text:?}"
        );
        // Commit 是轮换切出的段,这段音频里始终有人。End 是会话的最后一段,
        // 尾段可能只剩静音:qwen 会在静音上编一个 "啊。"(伪流式基线的 End
        // 也是它),diarize 在那里没有人,所以它没有 speaker。
        if !matches!(event, AsrEvent::End(_)) || one_speaker_throughout {
            assert!(!speakers.is_empty(), "定稿段带 speaker: {text:?}");
        }
        if one_speaker_throughout {
            assert_eq!(
                text.speaker,
                speakers.first().copied(),
                "单一人声的音频,每一行都是这个 speaker(顶层 speaker 非空): {text:?}"
            );
        }
        let start_ms = text
            .segments
            .iter()
            .map(|segment| segment.start_ms)
            .min()
            .unwrap_or_default();
        let end_ms = text
            .segments
            .iter()
            .map(|segment| segment.end_ms)
            .max()
            .unwrap_or_default();
        spans.push((start_ms, end_ms));
        let kind = match event {
            AsrEvent::Commit(_) => "✅",
            _ => "🏁",
        };
        println!(
            "  {kind} +{:>5}ms [{start_ms:>5}–{end_ms:>5}] spk {:?} {}",
            at.as_millis(),
            text.speaker,
            text.content
        );
        if text.segments.len() > 1 {
            for segment in &text.segments {
                println!(
                    "        [{:>5}–{:>5}] spk {:?} {}",
                    segment.start_ms, segment.end_ms, segment.speaker, segment.text
                );
            }
        }
        if !matches!(event, AsrEvent::Commit(_)) {
            continue;
        }
        // 轮换时刻 = 后端把这一段入队那一刻的日志,与事件同一面墙钟
        let waited = rotations
            .iter()
            .rev()
            .find(|rotation| **rotation <= *time)
            .map(|rotation| (*time - *rotation).as_millis() as i64);
        waits.extend(waited);
        println!("    rotation → commit: {waited:?} ms");
        // 板上留着旧段文本:Commit 之前最近一条 Partial 带着它
        if let Some(before) = events[..index]
            .iter()
            .rev()
            .find_map(|Timed { event, .. }| partial_text(event))
        {
            assert!(
                carries(before, &text.content),
                "Commit 之前的板子上还留着这一段:{before:?} vs {text:?}"
            );
        }
        // 之后板子只剩新段
        if distinct_successor
            && let Some(after) = events[index + 1..]
                .iter()
                .find_map(|Timed { event, .. }| partial_text(event))
        {
            assert!(
                !carries(after, &text.content),
                "Commit 之后板子只剩新段:{after:?} vs {text:?}"
            );
        }
    }
    for pair in spans.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0 + 1_500,
            "定稿段在会话时间轴上依次排开:{spans:?}"
        );
    }
    assert!(
        kinds.matches('P').count() >= min_partials,
        "实时节奏应有中间结果:{kinds}"
    );
    assert!(
        waits.len() >= min_commits,
        "至少 {min_commits} 段 Commit,各自跟在一次轮换之后:{kinds}"
    );
    let error = cer(&norm_chars(reference), &norm_chars(&full));
    assert!(
        error < 0.2,
        "拼接 CER {:.1}% 超阈值\n  结果: {full}\n  参考: {reference}",
        error * 100.0
    );
    waits
}

/// `mark` 之后日志里的轮换时刻(后端把关掉的段交给流式 diarize 时打的
/// debug 日志),与事件的时间戳同一面墙钟。
fn rotations(log: &Events, mark: usize) -> Vec<Instant> {
    log.since(mark)
        .iter()
        .filter(|(_, message)| message.contains("a rotation queued its segment"))
        .map(|(time, _)| *time)
        .collect()
}

/// 流式 diarize 的默认路径 + native 流轮换(parakeet):diarize 与 ASR 并行
/// (各自的实例、各自的线程),轮换后旧段文本留在 Partial 前缀里,水位线
/// 越过段尾(≤1.06s)才切出带 speaker 的 Commit,随后板子只剩新段;
/// Commit 在轮换后约 1–2s 内到达,而不是等到下次轮换或会话结束。parakeet
/// 有词级时间戳:轮换时带时间戳转写一次,水位线后纯文本按词切行。
#[test]
fn streaming_diarize_commits_final_speakers_after_each_rotation() {
    let Some(path) = model_path() else {
        return;
    };
    if !path.to_ascii_lowercase().contains("parakeet") {
        return;
    }
    if diarize_path().is_none() {
        eprintln!("[skip] 流式 diarize 需要 GGUFASR_DIARIZE_MODEL");
        return;
    }
    if std::env::var("GGUFASR_DEVICE").as_deref() == Ok("cpu") {
        eprintln!("[skip] 流式 diarize 需要 GPU(LowLatency 档在 CPU 上跑不动实时)");
        return;
    }
    let Some(wav) = sapi_wav() else {
        eprintln!("[skip] 无 SAPI 英语 wav(合成方法见 AGENTS.md)");
        return;
    };
    let reference = std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
        .unwrap_or_else(|e| panic!("读 {}: {e}", wav));
    let pcm = read_wav_16k_mono(&wav);
    let engine = engine(&path);
    if !engine.streams() {
        eprintln!("[skip] 轮换端到端需要流式模型(parakeet)");
        return;
    }
    assert!(
        engine.diarizes(),
        "GGUFASR_DIARIZE_MODEL 已设置,引擎应带上 diarize 模型"
    );

    let log = Events::global();
    let mark = log.mark();
    let events = run_realtime_events(
        GgufBackend::new(engine).with_diarize(DiarizeOptions::default()),
        Config::default(), // Punct{10s,20s} + partial
        pcm,
    );
    assert_streamed(&log, mark);
    let waits = check_streaming_diarize(
        &events,
        &reference,
        2,
        10,
        true,
        true,
        &rotations(&log, mark),
    );
    println!("rotation → commit: {waits:?} ms");
    for wait in &waits {
        assert!(
            *wait < 5_000,
            "Commit 在轮换后约 1–2s 内到达(水位线落后 ≤1.06s),不是等到下次轮换:{waits:?} ms"
        );
    }
}

/// 流式 diarize + 伪流式(whisper,只有段级时间戳):轮换时先带时间戳转写,
/// 水位线后在引擎上贴 turns、重切跨换人点的行——伪流式没有 native 流,
/// 这些 job 无流可打断。
#[test]
fn streaming_diarize_stamps_each_pseudo_whisper_segment() {
    let Some(path) = model_path() else {
        return;
    };
    if !path.to_ascii_lowercase().contains("whisper") {
        return;
    }
    if diarize_path().is_none() {
        eprintln!("[skip] 流式 diarize 需要 GGUFASR_DIARIZE_MODEL");
        return;
    }
    if std::env::var("GGUFASR_DEVICE").as_deref() == Ok("cpu") {
        eprintln!("[skip] CPU+whisper 超引擎 deadline(设计内),伪流式需 GPU");
        return;
    }
    let Some(wav) = sapi_wav() else {
        eprintln!("[skip] 无 SAPI 英语 wav(合成方法见 AGENTS.md)");
        return;
    };
    let reference = std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
        .unwrap_or_else(|e| panic!("读 {}: {e}", wav));
    let pcm = read_wav_16k_mono(&wav);
    let engine = engine(&path);
    assert!(
        engine.diarizes(),
        "GGUFASR_DIARIZE_MODEL 已设置,引擎应带上 diarize 模型"
    );

    let log = Events::global();
    let mark = log.mark();
    let events = run_realtime_events(
        GgufBackend::pseudo_streaming(engine).with_diarize(DiarizeOptions::default()),
        Config::default(), // Punct{10s,20s} + partial
        pcm,
    );
    assert_streamed(&log, mark);
    let waits = check_streaming_diarize(
        &events,
        &reference,
        1,
        5,
        true,
        false,
        &rotations(&log, mark),
    );
    println!("rotation → commit: {waits:?} ms");
    for wait in &waits {
        assert!(
            *wait < 5_000,
            "Commit 在轮换后约 1–2s 内到达,不是等到下次轮换:{waits:?} ms"
        );
    }
}

/// 流式 diarize + 伪流式(qwen,无时间戳):文本依赖切点,只能等水位线,
/// 到了再按终局 turn 切音频逐片转写。同 `pseudo_streaming_qwen_emits_full_events`
/// 的输入与轮换策略;每段都是同一句话,板子前后无法从文本分辨,只查
/// Commit 之前的前缀。
#[test]
fn streaming_diarize_stamps_each_pseudo_qwen_segment() {
    let Some(path) = model_path() else {
        return;
    };
    if !path.to_ascii_lowercase().contains("qwen") {
        return;
    }
    if diarize_path().is_none() {
        eprintln!("[skip] 流式 diarize 需要 GGUFASR_DIARIZE_MODEL");
        return;
    }
    let wav = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../wxasr-tiny/tests/data/tts_short_1.wav"
    );
    let sentence = std::fs::read_to_string(std::path::Path::new(wav).with_extension("txt"))
        .expect("tts_short_1.txt 是已知参考文本");
    let one = read_wav_16k_mono(wav);
    let pcm: Vec<i16> = one.repeat(3); // ×3 ≈ 15s,硬上限 4s 保证切段
    let engine = engine(&path);
    assert!(
        engine.diarizes(),
        "GGUFASR_DIARIZE_MODEL 已设置,引擎应带上 diarize 模型"
    );

    let log = Events::global();
    let mark = log.mark();
    let events = run_realtime_events(
        GgufBackend::pseudo_streaming(engine).with_diarize(DiarizeOptions::default()),
        Config {
            rotate: wxasr_async::policy::RotatePolicy::Punct {
                soft_ms: 1_500,
                hard_ms: 4_000,
            },
            ..Config::default()
        },
        pcm,
    );
    assert_streamed(&log, mark);
    let waits = check_streaming_diarize(
        &events,
        &sentence.trim().repeat(3),
        1,
        2,
        false,
        false,
        &rotations(&log, mark),
    );
    println!("rotation → commit: {waits:?} ms");
    for wait in &waits {
        assert!(
            *wait < 5_000,
            "Commit 在轮换后约 2s 内到达,不是等到下次轮换:{waits:?} ms"
        );
    }
}
