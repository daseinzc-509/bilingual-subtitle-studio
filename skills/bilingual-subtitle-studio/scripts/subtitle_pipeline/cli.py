"""命令行入口：串联抽音、ASR、分块/合入、缓读优化、QA、字幕导出、预览抽帧、MKV 软封装与 MP4 硬烧录。"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from .asr import run_asr
from .chunks import export_chunks, load_json, merge_chunks, save_json
from .config import (
    DEFAULT_ASS_STYLE,
    DEFAULT_INITIAL_PROMPT,
    DEFAULT_QA_THRESHOLDS,
)
from .ffmpeg_utils import (
    burn_mp4,
    extract_audio,
    mux_mkv,
    probe_media,
    render_preview_frames,
    summarize_probe,
)
from .pacing import DEFAULT_PACING_CONFIG, pace_subtitle_file
from .qa import run_qa
from .subtitle_io import export_subtitle_bundle


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _cmd_extract_audio(args: argparse.Namespace) -> int:
    out = extract_audio(
        Path(args.video),
        args.output,
        start=args.start,
        duration=args.duration,
        sample_rate=args.sample_rate,
    )
    _print_json({"status": "ok", "output_wav": str(out)})
    return 0


def _cmd_asr(args: argparse.Namespace) -> int:
    result = run_asr(
        args.audio,
        args.output_raw,
        chunks_dir=args.chunks_dir,
        chunk_size=args.chunk_size,
        context_size=args.context_size,
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        initial_prompt=args.initial_prompt,
        offset_seconds=args.offset,
        max_duration=args.max_duration,
        max_chars=args.max_chars,
        pause_gap=args.pause_gap,
        vad=not args.no_vad,
        vad_threshold=args.vad_threshold,
        vad_filter=args.vad_filter,
        beam_size=args.beam_size,
    )
    _print_json(
        {
            "status": "ok",
            "raw_asr_json": result["raw_asr_json"],
            "chunk_manifest": result["chunk_manifest"],
            "metrics": result["metrics"],
        }
    )
    return 0


def _cmd_chunk(args: argparse.Namespace) -> int:
    manifest = export_chunks(
        args.raw,
        args.chunks_dir,
        chunk_size=args.chunk_size,
        context_size=args.context_size,
    )
    _print_json({"status": "ok", "manifest": manifest})
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    merged = merge_chunks(
        args.raw,
        args.chunks_dir,
        args.output,
        allow_timestamp_edit=args.allow_timestamp_edit,
    )
    _print_json(
        {
            "status": "ok",
            "output": str(Path(args.output).resolve()),
            "segment_count": merged["segment_count"],
        }
    )
    return 0


def _cmd_pace(args: argparse.Namespace) -> int:
    media_duration = args.media_duration
    if media_duration is None and args.video:
        summary = summarize_probe(probe_media(Path(args.video)))
        media_duration = summary.get("duration")

    cfg = replace(
        DEFAULT_PACING_CONFIG,
        enable_merge=not args.no_merge,
        merge_short_threshold=args.merge_short_threshold,
        merge_max_gap=args.merge_max_gap,
        merge_max_duration=args.merge_max_duration,
        merge_max_zh_chars=args.merge_max_zh_chars,
        merge_max_it_chars=args.merge_max_source_chars,
        max_paced_duration=args.max_paced_duration,
    )
    paced = pace_subtitle_file(
        args.input,
        args.output,
        cfg=cfg,
        media_duration=media_duration,
    )
    _print_json(
        {
            "status": "ok",
            "output": str(Path(args.output).resolve()),
            "media_duration": media_duration,
            "segment_count": paced["segment_count"],
            "pacing_metrics": paced["pacing_metrics"],
        }
    )
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    data = load_json(args.input)
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise TypeError("输入 JSON 缺少 segments 列表")

    raw_segments = None
    if args.raw:
        raw_data = load_json(args.raw)
        raw_segments = raw_data.get("segments")

    glossary = args.glossary
    if glossary is None:
        cwd_glossary = Path.cwd() / "work" / "glossary.json"
        if cwd_glossary.is_file():
            glossary = str(cwd_glossary)

    source_lang = args.source_lang or data.get("language")
    report = run_qa(
        segments,
        raw_segments=raw_segments,
        glossary_path=glossary,
        source_lang=source_lang,
        max_duration=args.max_duration,
        strict_glossary=args.strict_glossary,
    )
    if args.report:
        save_json(args.report, report)
    _print_json(report)
    return 0 if report["ok"] else 2


def _cmd_export_subs(args: argparse.Namespace) -> int:
    data = load_json(args.input)
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise TypeError("输入 JSON 缺少 segments 列表")

    style = replace(
        DEFAULT_ASS_STYLE,
        font_name=args.font,
        zh_font_size=args.zh_size,
        it_font_size=args.source_size,
        margin_v=args.margin_v,
        zh_max_chars_per_line=args.zh_max_chars,
        it_max_chars_per_line=args.source_max_chars,
    )
    source_lang = args.source_lang or data.get("language")
    outputs = export_subtitle_bundle(
        segments,
        args.output_dir,
        args.basename,
        title=args.title,
        source_lang=source_lang,
        style=style,
        strip_zh_trailing_punct=not args.keep_trailing_punct,
    )
    _print_json({"status": "ok", "files": {k: str(v) for k, v in outputs.items()}})
    return 0


def _cmd_render_frames(args: argparse.Namespace) -> int:
    timestamps = [float(x.strip()) for x in args.timestamps.split(",") if x.strip()]
    frames = render_preview_frames(
        Path(args.video),
        args.ass,
        timestamps,
        args.output_dir,
        prefix=args.prefix,
    )
    _print_json({"status": "ok", "frames": [str(f) for f in frames]})
    return 0


def _cmd_mux_mkv(args: argparse.Namespace) -> int:
    res = mux_mkv(
        Path(args.video),
        args.output,
        bilingual_ass=args.bilingual_ass,
        zh_ass=args.zh_ass,
        source_srt=args.source_srt,
        source_lang=args.source_lang,
        verify=not args.no_verify,
    )
    _print_json({"status": "ok", **res})
    return 0


def _cmd_burn_mp4(args: argparse.Namespace) -> int:
    res = burn_mp4(
        Path(args.video),
        args.ass,
        args.output,
        encoder=args.encoder,
        crf=args.crf,
        preset=args.preset,
        nvenc_cq=args.nvenc_cq,
        nvenc_preset=args.nvenc_preset,
        verify=not args.no_verify,
    )
    _print_json({"status": "ok", **res})
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    probe = probe_media(args.input)
    _print_json(summarize_probe(probe))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subtitle_cli",
        description="Bilingual Subtitle Studio — 面向外语长视频与纪录片的离线双语字幕与视频合并流水线 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. extract-audio
    p_ext = sub.add_parser("extract-audio", help="抽取 16kHz 单声道 WAV 音频")
    p_ext.add_argument("--video", required=True, help="源视频路径")
    p_ext.add_argument("--output", required=True, help="输出 WAV 路径")
    p_ext.add_argument("--start", type=float, default=None, help="起始秒数（可选）")
    p_ext.add_argument("--duration", type=float, default=None, help="截取时长秒数（可选）")
    p_ext.add_argument("--sample-rate", type=int, default=16000, help="采样率，默认 16000")
    p_ext.set_defaults(func=_cmd_extract_audio)

    # 2. asr
    p_asr = sub.add_parser("asr", help="运行 faster-whisper + stable-ts 多语种离线 ASR")
    p_asr.add_argument("--audio", required=True, help="输入 WAV 音频路径")
    p_asr.add_argument("--output-raw", required=True, help="原始 ASR JSON 输出路径")
    p_asr.add_argument("--chunks-dir", default=None, help="自动导出待翻译分块 JSON 的目录（可选）")
    p_asr.add_argument("--chunk-size", type=int, default=60, help="每块条目数，默认 60")
    p_asr.add_argument("--context-size", type=int, default=3, help="分块前后上下文条数，默认 3")
    p_asr.add_argument("--offset", type=float, default=0.0, help="时间轴偏移秒数（片段抽音时设为起始秒）")
    p_asr.add_argument("--model", default="large-v3", help="Whisper 模型名，默认 large-v3")
    p_asr.add_argument("--device", default="cuda", help="运行设备，默认 cuda")
    p_asr.add_argument("--compute-type", default="int8_float16", help="CTranslate2 精度，默认 int8_float16")
    p_asr.add_argument(
        "--language",
        default=None,
        help="源音频语言代码（ISO-639-1，如 en/it/fr/de/es/ja/ko 等；留空或 auto 为自动检测）",
    )
    p_asr.add_argument("--initial-prompt", default=DEFAULT_INITIAL_PROMPT, help="定制专名引导词")
    p_asr.add_argument("--max-duration", type=float, default=5.5, help="重切分单条最长秒数，默认 5.5")
    p_asr.add_argument("--max-chars", type=int, default=92, help="重切分单条最大源语言字符数，默认 92")
    p_asr.add_argument("--pause-gap", type=float, default=0.55, help="自然停顿切分阈值（秒），默认 0.55")
    p_asr.add_argument("--no-vad", action="store_true", help="关闭 Silero VAD")
    p_asr.add_argument("--vad-threshold", type=float, default=0.35, help="VAD 阈值，默认 0.35")
    p_asr.add_argument(
        "--vad-filter",
        action="store_true",
        help="额外启用 faster-whisper 解码前置 Silero VAD（适合大段纯音乐）",
    )
    p_asr.add_argument("--beam-size", type=int, default=5, help="束搜索宽度，默认 5")
    p_asr.set_defaults(func=_cmd_asr)

    # 3. chunk
    p_chk = sub.add_parser("chunk", help="将 raw ASR JSON 重新分块导出")
    p_chk.add_argument("--raw", required=True, help="raw_asr.json 路径")
    p_chk.add_argument("--chunks-dir", required=True, help="分块输出目录")
    p_chk.add_argument("--chunk-size", type=int, default=60, help="每块条数")
    p_chk.add_argument("--context-size", type=int, default=3, help="上下文窗口条数")
    p_chk.set_defaults(func=_cmd_chunk)

    # 4. merge
    p_mrg = sub.add_parser("merge", help="将 Agent 纠偏/精译后的分块 JSON 合入统一 JSON")
    p_mrg.add_argument("--raw", required=True, help="raw_asr.json 路径")
    p_mrg.add_argument("--chunks-dir", required=True, help="分块目录")
    p_mrg.add_argument("--output", required=True, help="合入后的字幕 JSON 输出路径")
    p_mrg.add_argument("--allow-timestamp-edit", action="store_true", help="允许分块中微调时间轴")
    p_mrg.set_defaults(func=_cmd_merge)

    # 4b. pace
    p_pace = sub.add_parser(
        "pace",
        help="执行字幕节奏优化（相邻碎片短句合并 + 专业缓读延留）",
    )
    p_pace.add_argument("--input", required=True, help="输入字幕 JSON（例如 merged.json）")
    p_pace.add_argument("--output", required=True, help="输出字幕 JSON（例如 merged_paced.json）")
    p_pace.add_argument(
        "--media-duration",
        type=float,
        default=None,
        help="视频总时长（秒），用于限制最后一条字幕延留不越界",
    )
    p_pace.add_argument("--video", default=None, help="源视频路径（未传 --media-duration 时自动探测时长）")
    p_pace.add_argument("--no-merge", action="store_true", help="关闭碎片短句合并，仅执行缓读延留")
    p_pace.add_argument(
        "--merge-short-threshold",
        type=float,
        default=DEFAULT_PACING_CONFIG.merge_short_threshold,
        help="触发合并的短句时长阈值（秒），默认 2.2",
    )
    p_pace.add_argument(
        "--merge-max-gap",
        type=float,
        default=DEFAULT_PACING_CONFIG.merge_max_gap,
        help="允许合并的最大句间间隔（秒），默认 0.45",
    )
    p_pace.add_argument(
        "--merge-max-duration",
        type=float,
        default=DEFAULT_PACING_CONFIG.merge_max_duration,
        help="合并后允许的最大时长（秒），默认 7.2",
    )
    p_pace.add_argument(
        "--merge-max-zh-chars",
        type=int,
        default=DEFAULT_PACING_CONFIG.merge_max_zh_chars,
        help="合并后允许的最大中文字数，默认 32",
    )
    p_pace.add_argument(
        "--merge-max-source-chars",
        "--merge-max-it-chars",
        dest="merge_max_source_chars",
        type=int,
        default=DEFAULT_PACING_CONFIG.merge_max_it_chars,
        help="合并后允许的最大源语言字符数，默认 108",
    )
    p_pace.add_argument(
        "--max-paced-duration",
        type=float,
        default=DEFAULT_PACING_CONFIG.max_paced_duration,
        help="缓读延留后的单条建议上限（秒），默认 7.5",
    )
    p_pace.set_defaults(func=_cmd_pace)

    # 5. qa
    p_qa = sub.add_parser("qa", help="执行自动化字幕质量门禁校验")
    p_qa.add_argument("--input", required=True, help="待校验的合入字幕 JSON")
    p_qa.add_argument("--raw", default=None, help="用于比对 ID/条数的 raw_asr.json（可选）")
    p_qa.add_argument("--glossary", default=None, help="共享 glossary.json 路径（可选）")
    p_qa.add_argument(
        "--source-lang",
        default=None,
        help="源语言代码（可选，如 en/it/ja；日语设为 ja 可避免原文汉字被误报）",
    )
    p_qa.add_argument("--report", default=None, help="QA 报告 JSON 保存路径（可选）")
    p_qa.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help=f"单条最长时长告警阈值（秒），默认 {DEFAULT_QA_THRESHOLDS.max_segment_duration}",
    )
    p_qa.add_argument("--strict-glossary", action="store_true", help="将术语不一致视为阻断错误")
    p_qa.set_defaults(func=_cmd_qa)

    # 6. export-subs
    p_exp = sub.add_parser("export-subs", help="导出双语/纯中 ASS 与双语/纯中/原语 SRT")
    p_exp.add_argument("--input", required=True, help="合入后的字幕 JSON")
    p_exp.add_argument("--output-dir", required=True, help="字幕输出目录")
    p_exp.add_argument("--basename", required=True, help="输出文件名前缀")
    p_exp.add_argument("--title", default=None, help="ASS Script Info 标题")
    p_exp.add_argument(
        "--source-lang",
        default=None,
        help="源语言代码（可选，如 en/it/fr/de/es/ja/ko；不传则优先读取输入 JSON 的 language 字段）",
    )
    p_exp.add_argument(
        "--font",
        default=DEFAULT_ASS_STYLE.font_name,
        help=f"ASS 静态粗体字体名，默认 {DEFAULT_ASS_STYLE.font_name}（macOS/Linux 可按需指定）",
    )
    p_exp.add_argument("--zh-size", type=int, default=DEFAULT_ASS_STYLE.zh_font_size, help="中文字号")
    p_exp.add_argument(
        "--source-size",
        "--it-size",
        dest="source_size",
        type=int,
        default=DEFAULT_ASS_STYLE.it_font_size,
        help="外语（原语）字号",
    )
    p_exp.add_argument("--margin-v", type=int, default=DEFAULT_ASS_STYLE.margin_v, help="底部边距")
    p_exp.add_argument(
        "--zh-max-chars",
        type=int,
        default=DEFAULT_ASS_STYLE.zh_max_chars_per_line,
        help="中文单行最大字数，默认 24",
    )
    p_exp.add_argument(
        "--source-max-chars",
        "--it-max-chars",
        dest="source_max_chars",
        type=int,
        default=DEFAULT_ASS_STYLE.it_max_chars_per_line,
        help="外语（原语）单行最大字符数，默认 58",
    )
    p_exp.add_argument("--keep-trailing-punct", action="store_true", help="保留中文句末句号逗号")
    p_exp.set_defaults(func=_cmd_export_subs)

    # 7. render-frames
    p_frm = sub.add_parser("render-frames", help="渲染指定时间点的双语 ASS 字幕预览截图")
    p_frm.add_argument("--video", required=True, help="源视频路径")
    p_frm.add_argument("--ass", required=True, help="双语 ASS 文件路径")
    p_frm.add_argument("--timestamps", required=True, help="逗号分隔的时间点秒数，例如 65.5,78.0,1215.2")
    p_frm.add_argument("--output-dir", required=True, help="截图输出目录")
    p_frm.add_argument("--prefix", default="preview", help="截图文件名前缀")
    p_frm.set_defaults(func=_cmd_render_frames)

    # 8. mux-mkv
    p_mkv = sub.add_parser("mux-mkv", help="无损 MKV 三轨软封装（-c copy）")
    p_mkv.add_argument("--video", required=True, help="源视频路径")
    p_mkv.add_argument("--output", required=True, help="输出 MKV 路径")
    p_mkv.add_argument("--bilingual-ass", required=True, help="默认双语 ASS 路径")
    p_mkv.add_argument("--zh-ass", default=None, help="备选纯简体中文 ASS 路径")
    p_mkv.add_argument(
        "--source-srt",
        "--it-srt",
        dest="source_srt",
        default=None,
        help="备选原语 SRT 路径",
    )
    p_mkv.add_argument(
        "--source-lang",
        default=None,
        help="源语言代码（可选，用于设置 MKV 轨道语言元数据与标题，如 en/it/ja）",
    )
    p_mkv.add_argument("--no-verify", action="store_true", help="跳过封装后 ffprobe 自动校验")
    p_mkv.set_defaults(func=_cmd_mux_mkv)

    # 9. burn-mp4
    p_mp4 = sub.add_parser("burn-mp4", help="压制硬烧录双语字幕 MP4")
    p_mp4.add_argument("--video", required=True, help="源视频路径")
    p_mp4.add_argument("--ass", required=True, help="双语 ASS 路径")
    p_mp4.add_argument("--output", required=True, help="输出 MP4 路径")
    p_mp4.add_argument(
        "--encoder",
        choices=["libx264", "h264_nvenc"],
        default="libx264",
        help="视频编码器，默认 libx264（高画质）",
    )
    p_mp4.add_argument("--crf", type=int, default=18, help="libx264 CRF，默认 18")
    p_mp4.add_argument("--preset", default="medium", help="libx264 preset，默认 medium")
    p_mp4.add_argument("--nvenc-cq", type=int, default=19, help="h264_nvenc CQ，默认 19")
    p_mp4.add_argument("--nvenc-preset", default="p5", help="h264_nvenc preset，默认 p5")
    p_mp4.add_argument("--no-verify", action="store_true", help="跳过编码后 ffprobe 自动校验")
    p_mp4.set_defaults(func=_cmd_burn_mp4)

    # 10. probe
    p_prb = sub.add_parser("probe", help="使用 ffprobe 输出媒体流摘要")
    p_prb.add_argument("--input", required=True, help="媒体文件路径")
    p_prb.set_defaults(func=_cmd_probe)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1
