# 9 大实战避坑深度手册（Pitfall Checklist）

本手册记录了在外语长视频双语字幕制作与 FFmpeg 合并实战中经实测验证的高频陷阱及精确规避方式。

---

## 1. 元数据串台与文件名标反
- **现象**：源视频文件名与真实集数不符，或上游平台元数据/简介与真实视频画面内容不一致。
- **规避**：启动 ASR 前必须执行「`ffprobe` 流检查 + 3–5 帧抽帧看画面题材/角标 + 1–2 分钟音频试转」。严禁把未经媒体证实的外部简介写入 Whisper `--initial-prompt`。

## 2. 8GB 消费级 GPU 跑原生 PyTorch `large-v3.pt` 触发 WDDM 显存换页
- **现象**：桌面常驻应用已占 ~1–1.7GB VRAM，运行原生 PyTorch `large-v3.pt`（FP16 + 词级时间戳）会将 8GB 显存打满至 `~7.8GB`，触发 Windows WDDM 共享系统内存换页，GPU 功耗暴跌，速度退化 5 倍以上。
- **规避**：
  - 使用独立 Python 3.11 Conda/venv 环境安装 `faster-whisper` + `stable-ts`；
  - 采用 CTranslate2 量化精度 `compute_type="int8_float16"`（实测峰值仅 ~3.3GB VRAM，`RTF ≈ 0.13`）；
  - 避免向已装有不兼容依赖的旧环境直接 `pip install`，防止生态冲突。

## 3. 子进程找不到 `ffmpeg`（`WinError 2` / `FileNotFoundError`）
- **现象**：在独立 Conda/venv 环境中调用 Whisper 或音频工具时，若 `ffmpeg` 未加入系统全局 `PATH`，直接抛出 `FileNotFoundError`。
- **规避**：优先将 `ffmpeg` 安装至系统 `PATH`，或通过环境变量 `FFMPEG_BIN_DIR` 指定其 `bin` 目录；脚本入口会自动按 `FFMPEG_BIN_DIR` → 当前工作目录 `./ffmpeg/bin` → 系统 `PATH` 顺序探测，并将其注入子进程 `PATH` 头部。

## 4. Whisper 纯音乐/空镜头/片尾幻觉
- **高频幻觉特征**（以 YouTube/流媒体语料常见多语种模式为例）：
  - 感谢语：`Thanks for watching`、`Grazie a tutti per aver guardato il video.`、`请订阅点赞`
  - 广告与字幕站署名：`Amara.org`、`Sottotitoli creati dalla comunità...`、`Subtitles by...`
  - 纯音乐标记：`Musica`、`[Music]` 或单句无意义长拖尾（`>10s`）
- **规避**：必须设置 `condition_on_previous_text=False`；Pass 1 通读全片原始转写文本，对疑似幻觉段抽 1 帧空镜/试听音频确认后从 `raw_asr_clean.json` 中彻底剔除并重编 ID，绝不允许幻觉进入最终双语字幕。

## 5. Windows `libass` 下可变字体（Variable Font）变极细
- **现象**：`NotoSansSC-VF.ttf` 等可变字体在 Windows `libass` 中无视 `Bold=-1`，错误回退为 Hairline/Thin 字重，在亮白雪地、天空或浅色墙面背景上被黑描边吞没，几乎无法阅读。
- **规避**：强制使用静态粗体字体文件（Windows 默认优先静态粗体 `Microsoft YaHei`，macOS/Linux 可选用静态 Bold 思源黑体/黑体），并通过门禁 1 在最亮视频帧上实拍抽帧验证。

## 6. ASS 控制符注入与 JSON `null` 字符串化
- **ASS 转义**：`libass` 会把 `\N`、`\n`、`\h` 解析为强制换行和硬空格。导出 ASS 文本时必须先将 `\` 替换为 `\\\u2060`，再转义 `{` 和 `}`。
- **空值防护**：分块 JSON 读写中不得裸用 `str(item.get("zh", ""))`，当键值为 `null`（`None`）时会静默产出字符串 `"None"` 绕过空串检查；必须统一使用 `"" if val is None else str(val)`。

## 7. Windows `ffmpeg` `ass=` 滤镜路径转义与 B 帧 CFR 帧率漂移
- **路径坑**：含盘符冒号 `:` 与中文字符的绝对路径（如 `<盘符>:\中文路径\sub.ass`）在 FFmpeg `ass=` 滤镜图中极易解析失败。**解法**：执行 `ffmpeg` 时将字幕复制到临时目录 `sub.ass`，把子进程 `cwd` 切至该临时目录，仅传相对路径 `ass=sub.ass`。
- **B 帧帧率漂移与流泄露坑**：源 MKV 若含 B 帧和非零 `start_time`（如 `0.040s`），直接压制 MP4 会产生轻微 VFR 导致 `avg_frame_rate` 漂移（如 `25.00 → 24.88`）。**解法**：`burn-mp4` 强制附加 `-fps_mode cfr -map 0:v:0 -map 0:a:0 -sn`；`mux-mkv` 使用 `-map 0:V:0 -map 0:a` 排除 `attached_pic` 封面流。

## 8. `stable-ts` 前置 `vad_filter` 的取舍
- **实测经验**：`stable-ts` 自带后置 Silero VAD (`vad=True`) 已能有效收紧时间轴；额外开启 `faster-whisper` 前置 `vad_filter=True` 虽可拯救个别纯静音末尾词，但可能改变 30s 滑窗切点导致个别专名退化或重复词。因此默认保持 `vad_filter=False`，仅在整片存在超长纯音乐导致大面积错乱时按需开启 `--vad-filter`。

## 9. 软封装 MKV 播放器兼容性沟通
- Windows 自带「媒体播放器 / 电影和电视」与 macOS 自带 QuickTime Player 默认不渲染 MKV 内封 ASS 字幕，容易让用户误以为“没字幕”。
- 交付无损 MKV 审片时，必须同步用 `ffprobe` 校验字幕轨数量与默认标记，并明确提示推荐桌面播放器：**Windows 用 PotPlayer / VLC / mpv，macOS 用 IINA / VLC / mpv**；全平台免装软件播放请用最终硬烧录 MP4。
