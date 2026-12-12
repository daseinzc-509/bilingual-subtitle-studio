---
name: bilingual-subtitle-studio
description: >-
  End-to-end production workflow and reusable CLI for accurate bilingual subtitles and
  video muxing/burning on local foreign-language videos and documentaries. Use when the
  user asks to transcribe, translate, proofread, pace, style (SRT/ASS), soft-mux (MKV),
  or hard-burn (MP4) subtitles for local video files, or when optimizing subtitle reading
  speed, glossary consistency, and visual legibility.
---

# Bilingual Subtitle Studio（双语字幕工坊）

本 Skill 封装了一套经长视频实战验证的**五阶段 + 双门禁**专业双语字幕制作流水线与自带跨平台 CLI 脚本，兼顾离线高精度、零外部 API 费用、字幕组级专名准确性、从容阅读节奏与高对比度视觉体验。

- 深度实测排坑手册：[references/pitfall-checklist.md](./references/pitfall-checklist.md)
- 缓读合并参数、双语 ASS 样式与 QA 阈值规范：[references/pacing-and-style-spec.md](./references/pacing-and-style-spec.md)
- 自带可复用 CLI 入口：[scripts/subtitle_cli.py](./scripts/subtitle_cli.py)（支持任意工作目录直接调用）

## 适用范围

适用于各类本地外语长视频、纪录片、访谈或课程视频（支持 `.mkv` / `.mp4` / `.mov` 等常见容器，覆盖英、意、法、德、西、日、韩、俄、葡等多语种）的高精度离线语音转写、专名考证双语精译、专业缓读调轴、抗亮背景 ASS/SRT 排版以及无损 MKV + 硬烧录 MP4 交付。

## 五阶段 + 双门禁标准 SOP

### 阶段 0：只读媒体实证与环境隔离（严禁盲信文件名与外部元数据）
1. 用 `ffprobe`（或 `subtitle_cli.py probe`）检查源视频分辨率、帧率、编码、音轨语言、**是否已内封软字幕**（若有现成软字幕，直接提取后进入阶段 3 精译，无需 ASR）。
2. 抽 3–5 帧画面检查：是否存在底部硬字幕、原片左下/右下角地名条位置、以及大面积高亮度纯白/雪地背景；多集任务务必抽查片头/片尾核实真实集数与题材。
3. **只读保护原件与隔离环境**：源视频字节级只读不动，产出放入独立输出目录；若本机已有旧 Whisper/PyTorch 环境，新建独立 Python 3.11 Conda/venv 环境安装 `faster-whisper` + `stable-ts`。

### 阶段 1：2 分钟高难度试样验收（门禁 1）
- 抽取最具挑战性的 1–2 分钟片段（优先覆盖**高亮度背景 + 原片角标 + 采访/专名**），端到端跑通 `extract-audio → asr → 纠偏精译 → export-subs → render-frames`。
- 向用户展示真实视频帧双语渲染截图、GPU 峰值显存/RTF 与双语译文样段，确认字号配色与译风后再跑全片。

### 阶段 2：防爆显存高精度离线 ASR
- 在 8GB 消费级 GPU 上，**严禁**在桌面常驻显存环境下直接跑原生 PyTorch `large-v3.pt`（易触发 WDDM 共享内存换页退化 5 倍以上）。
- 强制使用 `faster-whisper (large-v3, compute_type="int8_float16")` + `stable-ts`（Silero VAD + 词级重切分 + `condition_on_previous_text=False` + 领域定制 `--initial-prompt`）。
- 确保 `ffmpeg` / `ffprobe` 已加入系统 `PATH`，或通过环境变量 `FFMPEG_BIN_DIR` 指定其 `bin` 目录。

### 阶段 3：三步字幕组级精译、专业缓读与自动化 QA
1. **Pass 1（静音幻觉清洗 + 专名考证 + 术语表）**：通读全片转写文本，删除纯音乐/空镜头/片尾的 Whisper 幻觉（详见 [pitfall-checklist.md](./references/pitfall-checklist.md)），考证地名/人名/专业词拼写并建立跨集共享 `glossary.json`。
2. **Pass 2（滑动窗口上下文精译）**：按分块（保留前后上下文窗口）同步完成原语标点/大小写规范化与信达雅中文翻译，确保 `id` 与原文 `it_raw` 100% 对齐。
3. **Pass 3（专业缓读 `pace` + 严格 QA）**：
   - 运行 `subtitle_cli.py pace`：先智能合并相邻 `<2.2s` 碎片半句（不跨 `?` 问句、不爆行），再叠加提前 `0.12s` 入画 + 句尾延留 `+0.80s` + 消除 `0.04–0.40s` 闪黑间隙，强保证零重叠与 `>=20ms` 厘秒可见时长。
   - 运行 `subtitle_cli.py qa --glossary glossary.json --max-duration 7.5 --strict-glossary`（日语等含汉字源语言加 `--source-lang ja`），达成 **0 Error**（并尽量清零 Warning）后才放行导出。

### 阶段 4：抗亮背景双语排版 + 无损多轨 MKV 软封装（门禁 2）
- 运行 `subtitle_cli.py export-subs`（可加 `--source-lang en|it|ja|fr|de|es` 等）同时输出 `.srt`（双语/纯中/原语）与 `.ass`（双语/纯中）。
- **字体铁律**：Windows `libass` 严禁使用可变字体（如 `NotoSansSC-VF.ttf`），强制使用静态粗体（默认 `Microsoft YaHei`, `Bold=-1`；macOS/Linux 可通过 `export-subs --font` 指定静态 Bold 字体）+ 纯黑粗描边与阴影 + 双语色阶区分（主白副暖黄）。
- 运行 `subtitle_cli.py mux-mkv` 秒出无损三轨 MKV（默认双语 ASS + 备选纯中 ASS + 原语 SRT），并主动提醒用户桌面审片使用 **PotPlayer / VLC / mpv（Windows）** 或 **IINA / VLC / mpv（macOS）**（系统自带播放器默认不渲染 MKV 内封 ASS）。

### 阶段 5：审片定稿与 CFR 硬烧录 MP4 压制
- 待用户审片确认内容与节奏定稿后，运行 `subtitle_cli.py burn-mp4`：
  - 极致画质：`--encoder libx264 --crf 18 --preset medium`
  - 极速压制：`--encoder h264_nvenc --nvenc-cq 19 --nvenc-preset p5`
- 压制命令已内置 `-fps_mode cfr -map 0:v:0 -map 0:a:0 -sn` 与临时目录相对路径 `ass=sub.ass` 防转义，并自动执行 `ffprobe` 校验。
- **终检必做**：从最终成品 MP4 直接裸抽 2–4 帧静帧肉眼核验画质与硬字幕像素渲染无误，确认源视频未变动后交付。

## 自带 CLI 快速调用示例

在任意项目目录下调用本插件自带脚本（将 `<PLUGIN_SCRIPTS>` 替换为本 Skill 的 `scripts` 目录路径，`<PY>` 替换为装有 `faster-whisper` + `stable-ts` 的 Python 解释器；若 `ffmpeg` 不在系统 `PATH`，先设置 `FFMPEG_BIN_DIR` 环境变量）：

```bash
# 0. 媒体流探查
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py probe --input "input.mkv"

# 1. 抽音 & 离线 ASR（--language 可省略以自动检测，或指定 en / it / fr / de / ja 等）
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py extract-audio --video "input.mkv" --output work/audio.wav
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py asr --audio work/audio.wav --output-raw work/raw_asr.json --chunks-dir work/chunks --language en

# 2. 合并精译分块 → 缓读优化 → 严格 QA
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py merge --raw work/raw_asr_clean.json --chunks-dir work/chunks_clean --output work/merged.json
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py pace --input work/merged.json --output work/merged_paced.json --video "input.mkv"
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py qa --input work/merged_paced.json --glossary work/glossary.json --source-lang en --max-duration 7.5 --strict-glossary

# 3. 导出字幕 → 渲染抽帧 → 无损三轨 MKV → 硬烧录 MP4
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py export-subs --input work/merged_paced.json --output-dir output/subs --basename "video_ep1" --source-lang en
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py render-frames --video "input.mkv" --ass "output/subs/video_ep1_中英双语.ass" --timestamps "65.0,600.0" --output-dir work/frames
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py mux-mkv --video "input.mkv" --output "output/video_ep1_双语.mkv" --bilingual-ass "output/subs/video_ep1_中英双语.ass" --zh-ass "output/subs/video_ep1_简体中文.ass" --source-srt "output/subs/video_ep1_英语.srt" --source-lang en
<PY> <PLUGIN_SCRIPTS>/subtitle_cli.py burn-mp4 --video "input.mkv" --ass "output/subs/video_ep1_中英双语.ass" --output "output/video_ep1_双语_硬字幕.mp4" --encoder libx264 --crf 18
```
