<p align="center">
  <img src="assets/logo.png" alt="Bilingual Subtitle Studio Logo" width="128" />
</p>

# 双语字幕工坊 (Bilingual Subtitle Studio)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)

面向外语长视频、纪录片、访谈与课程视频的 **Antigravity 插件** 与 **跨平台离线双语字幕制作 CLI 流水线**。涵盖从原始媒体实证排查、8GB 显存防爆量化离线 ASR、三步专名精译与术语表门禁、专业缓读与碎片短句合并、抗高亮度背景双语 ASS 排版，到无损多轨 MKV 软封装与恒定帧率（CFR）硬烧录 MP4 的完整端到端工程工作流。

---

## 核心特性

- **媒体实证与原件只读保护**：内置 `probe` 与 `render-frames`，开工前先核查流编码、帧率、音轨与高亮度背景，禁止覆盖原始视频与原始字幕 JSON。
- **8GB 消费级 GPU 防爆显存离线 ASR**：基于 `faster-whisper (large-v3, int8_float16)` + `stable-ts`（Silero VAD + 词级时间戳智能重切分），避免原生 PyTorch `large-v3` 触发 WDDM 显存换页，实测峰值显存 ~3.3GB、`RTF ≈ 0.13`。
- **跨语种通用设计**：支持英、意、法、德、西、日、韩、俄、葡等多语种（也支持 Whisper 自动检测语言），自动适配 MKV 轨道 ISO-639-2 元数据、字幕命名后缀及日语原文 CJK 放行校验。
- **专业缓读与碎片合并 (`pace`)**：智能合并 `<2.2s` 碎片半句（保护问句不跨问答、按标点无缝衔接中文、防折行爆行），叠加提前 `0.12s` 入画、句尾 `+0.80s` 延留与微短闪黑消除，并由整数毫秒护栏强保证严格单调递增、零重叠与 ASS 厘秒可见性。
- **自动化 QA 质量门禁 (`qa`)**：全量检查 ID 一致性、时间轴合法性、空译/漏译、中文字速（CPS）、双语智能折行行宽以及跨集共享 `glossary.json` 术语一致性（支持 `--strict-glossary` 阻断）。
- **抗高亮度背景双语排版与双成品交付**：
  - 规避 Windows `libass` 可变字体变细坑，默认静态粗体高对比度主白副暖黄样式；
  - 规避 FFmpeg `ass=` 滤镜中文/盘符路径转义坑与 B 帧 CFR 帧率漂移坑；
  - 支持「先秒封无损三轨 MKV 审片（默认双语 ASS + 纯中 ASS + 原语 SRT）→ 定稿后压制 CFR 硬烧录 MP4（`libx264` / `h264_nvenc`）」，封装与压制后自动执行 `ffprobe` 校验。

---

## 快速开始

### 1. 环境准备（推荐 Conda Python 3.11 独立环境）

```bash
# 创建并激活独立 Python 3.11 环境
conda create -n subtitle_asr python=3.11 -y
conda activate subtitle_asr

# （如使用 NVIDIA GPU）请先按本机 CUDA 版本安装 PyTorch，例如：
# pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装核心离线 ASR 依赖
pip install -r requirements.txt

# （可选）安装测试与代码检查工具
pip install pytest ruff
```

> 仅使用时间轴处理（`chunk` / `merge` / `pace` / `qa` / `export-subs`）或 FFmpeg 封装/压制（`probe` / `extract-audio` / `render-frames` / `mux-mkv` / `burn-mp4`）时，无需安装 PyTorch / Whisper，仅需 Python 3.11+ 与 FFmpeg。

### 2. 安装与配置 FFmpeg

确保系统已安装带 `libass`（`--enable-libass`）支持的 FFmpeg 与 FFprobe：

- **Windows**：可通过 `winget install Gyan.FFmpeg` 安装并加入系统 `PATH`；若使用便携解压包，设置环境变量 `FFMPEG_BIN_DIR` 指向 `bin` 目录即可：
  ```powershell
  $env:FFMPEG_BIN_DIR = "/path/to/ffmpeg/bin"
  ```
- **macOS**：`brew install ffmpeg`
- **Linux (Ubuntu/Debian)**：`sudo apt update && sudo apt install -y ffmpeg`

> 探测优先级：`FFMPEG_BIN_DIR` 环境变量 → 当前工作目录 `./ffmpeg/bin` → 系统 `PATH`。

---

## 作为 Antigravity 插件安装

将本仓库克隆（或复制）到 Antigravity 全局插件目录即可启用：

- **macOS / Linux**：
  ```bash
  git clone https://github.com/daseinzc-509/bilingual-subtitle-studio.git \
    ~/.gemini/config/plugins/bilingual-subtitle-studio
  ```
- **Windows (PowerShell)**：
  ```powershell
  git clone https://github.com/daseinzc-509/bilingual-subtitle-studio.git `
    "$env:USERPROFILE\.gemini\config\plugins\bilingual-subtitle-studio"
  ```

安装后即可在 Antigravity 中直接使用推荐提示词：
- “帮我把本地这个外语视频精准翻译成中英/中意双语字幕，并输出无损 MKV 和硬字幕 MP4”
- “用专业缓读算法优化现有字幕时间轴，消除句间闪黑并合并碎片短句”
- “把外挂双语 ASS 字幕压制成高画质恒定帧率 MP4，并在亮背景上抽帧检验清晰度”

---

## 独立 CLI 端到端示例

脚本入口位于 `skills/bilingual-subtitle-studio/scripts/subtitle_cli.py`，可在任意工作目录调用：

```bash
CLI="skills/bilingual-subtitle-studio/scripts/subtitle_cli.py"

# 1. 媒体流探测（检查编码、帧率、分辨率与已有软字幕）
python "$CLI" probe --input "input.mkv"

# 2. 抽取 16kHz 单声道 WAV 音频（可加 --start / --duration 先做 2 分钟试样）
python "$CLI" extract-audio --video "input.mkv" --output work/audio.wav

# 3. 离线高精度 ASR 并自动导出带滑动上下文的待译分块
#    --language 可指定 en / it / fr / de / es / ja / ko 等，留空或 auto 自动检测
python "$CLI" asr \
  --audio work/audio.wav \
  --output-raw work/raw_asr.json \
  --chunks-dir work/chunks \
  --language en

# 4. 完成分块纠偏与翻译后，严格校验并合入统一 JSON
python "$CLI" merge \
  --raw work/raw_asr.json \
  --chunks-dir work/chunks \
  --output work/merged.json

# 5. 执行专业缓读与碎片短句合并（自动探测源视频时长防止末条越界）
python "$CLI" pace \
  --input work/merged.json \
  --output work/merged_paced.json \
  --video "input.mkv"

# 6. 自动化质量门禁 QA（0 Error 方可放行导出）
python "$CLI" qa \
  --input work/merged_paced.json \
  --glossary work/glossary.json \
  --source-lang en \
  --max-duration 7.5 \
  --strict-glossary \
  --report work/qa_report.json

# 7. 一键导出 5 件套字幕（双语/纯中 ASS + 双语/纯中/原语 SRT；macOS/Linux 可加 --font 指定静态粗体字体）
python "$CLI" export-subs \
  --input work/merged_paced.json \
  --output-dir output/subs \
  --basename "episode_01" \
  --source-lang en

# 8. 在高亮度关键帧上渲染双语 ASS 预览截图验收清晰度
python "$CLI" render-frames \
  --video "input.mkv" \
  --ass "output/subs/episode_01_中英双语.ass" \
  --timestamps "65.0,600.0" \
  --output-dir work/frames

# 9. 秒封无损三轨 MKV 审片（自动执行 ffprobe 校验）
python "$CLI" mux-mkv \
  --video "input.mkv" \
  --output "output/episode_01_双语.mkv" \
  --bilingual-ass "output/subs/episode_01_中英双语.ass" \
  --zh-ass "output/subs/episode_01_简体中文.ass" \
  --source-srt "output/subs/episode_01_英语.srt" \
  --source-lang en

# 10. 审片定稿后压制恒定帧率（CFR）硬烧录 MP4
python "$CLI" burn-mp4 \
  --video "input.mkv" \
  --ass "output/subs/episode_01_中英双语.ass" \
  --output "output/episode_01_双语_硬字幕.mp4" \
  --encoder libx264 --crf 18 --preset medium
```

> **桌面播放器提示**：审片无损 MKV 内封 ASS 字幕推荐使用 **PotPlayer / VLC / mpv（Windows）** 或 **IINA / VLC / mpv（macOS）**；系统自带播放器通常不渲染 MKV 内封 ASS。全平台免装软件播放请使用最终硬烧录 MP4。

### 共享术语表 `glossary.json` 格式示例

支持 `source`（通用多语种）或 `it`（兼容旧格式）作为原文键，并支持 `aliases` 与 `zh_aliases`：

```json
{
  "terms": [
    {
      "source": "Aurora Borealis",
      "aliases": ["Northern Lights"],
      "zh": "北极光"
    },
    {
      "source": "cryolite",
      "zh": "冰晶石"
    }
  ]
}
```

---

## 仓库结构

```text
bilingual-subtitle-studio/
├── plugin.json                                           # Antigravity 插件清单
├── README.md                                             # 项目说明文档
├── LICENSE                                               # MIT 开源协议
├── requirements.txt                                      # 核心依赖清单
├── pyproject.toml                                        # pytest 与 ruff 配置
├── assets/
│   └── logo.png                                          # 插件图标
├── skills/
│   └── bilingual-subtitle-studio/
│       ├── SKILL.md                                      # 五阶段 + 双门禁主 SOP
│       ├── references/
│       │   ├── pitfall-checklist.md                      # 9 大实战排坑手册
│       │   └── pacing-and-style-spec.md                  # 缓读算法、ASS 样式与 QA 规范
│       └── scripts/
│           ├── subtitle_cli.py                           # CLI 入口脚本
│           └── subtitle_pipeline/                        # 核心 Python 包
│               ├── asr.py                                # faster-whisper + stable-ts 词级重切分
│               ├── chunks.py                             # 滑动上下文分块导出与严格合入
│               ├── cli.py                                # 子命令解析与调度
│               ├── config.py                             # 跨平台 FFmpeg 探测、多语种与样式配置
│               ├── ffmpeg_utils.py                       # probe/抽音/抽帧/无损 MKV/CFR 硬烧录 MP4
│               ├── pacing.py                             # 碎片合并、缓读延留与时间轴不变量护栏
│               ├── qa.py                                 # 自动化质量门禁与术语一致性校验
│               └── subtitle_io.py                        # 双语智能折行与 ASS/SRT 导出
└── tests/
    ├── conftest.py                                       # 测试路径引导
    ├── test_pacing.py                                    # 缓读与标点拼接单元测试
    └── test_pipeline.py                                  # 核心流水线、多语种与 FFmpeg 端到端测试
```

---

## 开发测试与质量检查

```bash
# 代码静态检查
ruff check skills/bilingual-subtitle-studio/scripts tests

# 字节码编译检查
python -m py_compile skills/bilingual-subtitle-studio/scripts/subtitle_cli.py \
  skills/bilingual-subtitle-studio/scripts/subtitle_pipeline/*.py

# 运行完整单元测试与 FFmpeg 端到端集成测试
pytest -v
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
