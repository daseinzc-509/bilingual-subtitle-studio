"""FFmpeg / FFprobe 封装工具：抽音、媒体探测、预览抽帧、无损 MKV 软封装与硬烧录 MP4。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .config import get_ffmpeg_bin_dir, get_language_config


def build_ffmpeg_env(ffmpeg_bin_dir: Path | None = None) -> dict[str, str]:
    """构造子进程环境变量；若配置了 FFmpeg 目录且存在，则将其注入 PATH 首部。"""
    env = os.environ.copy()
    bin_dir = Path(ffmpeg_bin_dir) if ffmpeg_bin_dir is not None else get_ffmpeg_bin_dir()
    if bin_dir is not None and bin_dir.exists():
        bin_str = str(bin_dir.resolve())
        current_path = env.get("PATH", "")
        parts = [p for p in current_path.split(os.pathsep) if p]
        normalized = {os.path.normcase(os.path.normpath(p)) for p in parts}
        if os.path.normcase(os.path.normpath(bin_str)) not in normalized:
            env["PATH"] = f"{bin_str}{os.pathsep}{current_path}" if current_path else bin_str
    return env


def resolve_binary(name: str, ffmpeg_bin_dir: Path | None = None) -> Path:
    """解析 ffmpeg / ffprobe 可执行文件绝对路径（支持 FFMPEG_BIN_DIR 与系统 PATH）。"""
    bin_dir = Path(ffmpeg_bin_dir) if ffmpeg_bin_dir is not None else get_ffmpeg_bin_dir()
    if bin_dir is not None:
        candidates = (
            [bin_dir / f"{name}.exe", bin_dir / name]
            if os.name == "nt"
            else [bin_dir / name]
        )
        for candidate in candidates:
            if candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK)):
                return candidate.resolve()

    found = shutil.which(name, path=build_ffmpeg_env(bin_dir).get("PATH"))
    if found:
        return Path(found).resolve()

    hint = (
        f"指定目录不存在或不含该程序：{bin_dir}；"
        if bin_dir is not None
        else ""
    )
    raise FileNotFoundError(
        f"未找到可执行文件 '{name}'。{hint}请安装 FFmpeg 并将其加入系统 PATH，"
        f"或通过环境变量 FFMPEG_BIN_DIR 指定其 bin 目录。"
    )


def _run_subprocess(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    ffmpeg_bin_dir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """统一执行外部命令并在失败时抛出包含 stderr 的明确异常。"""
    env = build_ffmpeg_env(ffmpeg_bin_dir)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        stderr_tail = "\n".join(proc.stderr.strip().splitlines()[-20:])
        raise RuntimeError(
            f"命令执行失败（退出码 {proc.returncode}）：{' '.join(cmd)}\n{stderr_tail}"
        )
    return proc


def probe_media(
    media_path: str | Path,
    *,
    ffmpeg_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """调用 ffprobe 获取媒体文件的完整 JSON 元数据。"""
    path = Path(media_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"媒体文件不存在：{path}")

    ffprobe = resolve_binary("ffprobe", ffmpeg_bin_dir)
    cmd = [
        str(ffprobe),
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    proc = _run_subprocess(cmd, ffmpeg_bin_dir=ffmpeg_bin_dir)
    return json.loads(proc.stdout)


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_val = float(den)
        return float(num) / den_val if den_val != 0 else None
    return float(rate_str)


def summarize_probe(probe_data: dict[str, Any]) -> dict[str, Any]:
    """提取 ffprobe 关键摘要信息（视频、音频、字幕轨与总时长）。"""
    streams = probe_data.get("streams", [])
    fmt = probe_data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    sub_streams = [s for s in streams if s.get("codec_type") == "subtitle"]

    duration_raw = fmt.get("duration")
    duration = float(duration_raw) if duration_raw is not None else None

    subtitle_summary = []
    for idx, s in enumerate(sub_streams):
        tags = s.get("tags") or {}
        disp = s.get("disposition") or {}
        subtitle_summary.append(
            {
                "subtitle_index": idx,
                "codec_name": s.get("codec_name"),
                "language": tags.get("language"),
                "title": tags.get("title"),
                "default": bool(disp.get("default")),
            }
        )

    return {
        "format_name": fmt.get("format_name"),
        "duration": duration,
        "size_bytes": int(fmt["size"]) if fmt.get("size") is not None else None,
        "video": (
            {
                "codec_name": video_stream.get("codec_name"),
                "width": video_stream.get("width"),
                "height": video_stream.get("height"),
                "fps": _parse_fps(
                    video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate")
                ),
                "pix_fmt": video_stream.get("pix_fmt"),
            }
            if video_stream
            else None
        ),
        "audio": (
            {
                "codec_name": audio_stream.get("codec_name"),
                "profile": audio_stream.get("profile"),
                "sample_rate": int(audio_stream["sample_rate"])
                if audio_stream.get("sample_rate")
                else None,
                "channels": audio_stream.get("channels"),
                "language": (audio_stream.get("tags") or {}).get("language"),
            }
            if audio_stream
            else None
        ),
        "subtitles": subtitle_summary,
    }


def verify_media_output(
    output_path: str | Path,
    *,
    reference_probe: dict[str, Any] | None = None,
    duration_tolerance: float = 0.5,
    expected_subtitle_count: int | None = None,
    expected_default_subtitle_index: int | None = None,
    ffmpeg_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """使用 ffprobe 自动校验成品 MKV/MP4 的音视频与字幕流一致性。"""
    probe = probe_media(output_path, ffmpeg_bin_dir=ffmpeg_bin_dir)
    summary = summarize_probe(probe)
    errors: list[str] = []

    if summary["video"] is None:
        errors.append("输出文件缺少视频流")
    if summary["audio"] is None:
        errors.append("输出文件缺少音频流")

    if reference_probe is not None:
        ref = summarize_probe(reference_probe)
        if summary["video"] and ref["video"]:
            if (
                summary["video"]["width"] != ref["video"]["width"]
                or summary["video"]["height"] != ref["video"]["height"]
            ):
                errors.append(
                    f"分辨率不一致：期望 {ref['video']['width']}x{ref['video']['height']}，"
                    f"实际 {summary['video']['width']}x{summary['video']['height']}"
                )
            if (
                ref["video"]["fps"]
                and summary["video"]["fps"]
                and abs(summary["video"]["fps"] - ref["video"]["fps"]) > 0.1
            ):
                errors.append(
                    f"帧率不一致：期望 {ref['video']['fps']:.2f}，"
                    f"实际 {summary['video']['fps']:.2f}"
                )
        if summary["duration"] is not None and ref["duration"] is not None:
            diff = abs(summary["duration"] - ref["duration"])
            if diff > duration_tolerance:
                errors.append(
                    f"总时长偏差过大：{diff:.3f}s（阈值 {duration_tolerance:.3f}s）"
                )

    if expected_subtitle_count is not None:
        actual_count = len(summary["subtitles"])
        if actual_count != expected_subtitle_count:
            errors.append(
                f"字幕轨数量不一致：期望 {expected_subtitle_count}，实际 {actual_count}"
            )

    if expected_default_subtitle_index is not None:
        subs = summary["subtitles"]
        if expected_default_subtitle_index >= len(subs):
            errors.append("期望默认字幕轨索引越界")
        else:
            if not subs[expected_default_subtitle_index]["default"]:
                errors.append(
                    f"字幕轨 #{expected_default_subtitle_index} 未正确标记为 default"
                )
            extra_defaults = [
                s["subtitle_index"]
                for s in subs
                if s["subtitle_index"] != expected_default_subtitle_index and s["default"]
            ]
            if extra_defaults:
                errors.append(
                    f"非默认字幕轨被错误标记为 default：{extra_defaults}"
                )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "summary": summary,
    }


def extract_audio(
    video_path: str | Path,
    output_wav: str | Path,
    *,
    start: float | None = None,
    duration: float | None = None,
    sample_rate: int = 16000,
    ffmpeg_bin_dir: Path | None = None,
) -> Path:
    """无损抽取 16kHz 单声道 PCM WAV 音频，支持整片或指定起止片段。"""
    src = Path(video_path).resolve()
    dst = Path(output_wav).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"源视频不存在：{src}")
    if start is not None and start < 0:
        raise ValueError(f"start 不能为负数：{start}")
    if duration is not None and duration <= 0:
        raise ValueError(f"duration 必须大于 0：{duration}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_binary("ffmpeg", ffmpeg_bin_dir)

    cmd: list[str] = [str(ffmpeg), "-y", "-hide_banner", "-loglevel", "error"]
    if start is not None and start > 0:
        cmd.extend(["-ss", f"{start:.3f}"])
    cmd.extend(["-i", str(src)])
    if duration is not None:
        cmd.extend(["-t", f"{duration:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )
    _run_subprocess(cmd, ffmpeg_bin_dir=ffmpeg_bin_dir)
    return dst


def render_preview_frames(
    video_path: str | Path,
    ass_path: str | Path,
    timestamps: Iterable[float],
    output_dir: str | Path,
    *,
    prefix: str = "frame",
    ffmpeg_bin_dir: Path | None = None,
) -> list[Path]:
    """渲染指定视频时间点的双语 ASS 字幕预览帧（PNG），规避 Windows 路径转义问题。

    采用提前 2 秒定位 + -copyts 保留原始视频 PTS + 输出侧精确 -ss，
    确保 libass 严格按照原始时间轴渲染对应时刻字幕。
    """
    src = Path(video_path).resolve()
    ass = Path(ass_path).resolve()
    out_dir = Path(output_dir).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"源视频不存在：{src}")
    if not ass.is_file():
        raise FileNotFoundError(f"ASS 字幕文件不存在：{ass}")

    ts_list = [float(t) for t in timestamps]
    if not ts_list:
        raise ValueError("timestamps 不能为空")

    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_binary("ffmpeg", ffmpeg_bin_dir)
    rendered: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="ass_preview_") as tmp_str:
        tmp_dir = Path(tmp_str)
        safe_ass = tmp_dir / "sub.ass"
        shutil.copy2(ass, safe_ass)

        for idx, ts in enumerate(ts_list, start=1):
            if ts < 0:
                raise ValueError(f"时间点不能为负数：{ts}")
            seek_pre = max(0.0, ts - 2.0)
            out_png = out_dir / f"{prefix}_{idx:02d}_{ts:07.2f}s.png"

            cmd = [
                str(ffmpeg),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{seek_pre:.3f}",
                "-copyts",
                "-i",
                str(src),
                "-ss",
                f"{ts:.3f}",
                "-vf",
                "ass=sub.ass",
                "-frames:v",
                "1",
                str(out_png),
            ]
            _run_subprocess(cmd, cwd=tmp_dir, ffmpeg_bin_dir=ffmpeg_bin_dir)
            if not out_png.is_file() or out_png.stat().st_size == 0:
                raise RuntimeError(f"预览帧生成失败或为空：{out_png}")
            rendered.append(out_png)

    return rendered


def mux_mkv(
    video_path: str | Path,
    output_mkv: str | Path,
    *,
    bilingual_ass: str | Path,
    zh_ass: str | Path | None = None,
    source_srt: str | Path | None = None,
    it_srt: str | Path | None = None,
    source_lang: str | None = None,
    verify: bool = True,
    ffmpeg_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """无损 MKV 软封装（-c copy）：默认双语 ASS + 可选纯简体中文 ASS + 可选原语 SRT。"""
    src = Path(video_path).resolve()
    dst = Path(output_mkv).resolve()
    bi_path = Path(bilingual_ass).resolve()

    if not src.is_file():
        raise FileNotFoundError(f"源视频不存在：{src}")
    if not bi_path.is_file():
        raise FileNotFoundError(f"双语 ASS 字幕不存在：{bi_path}")
    if src == dst:
        raise ValueError("禁止覆盖源视频文件，请指定独立的输出路径")

    if source_srt is not None and it_srt is not None:
        if Path(source_srt).resolve() != Path(it_srt).resolve():
            raise ValueError("不能同时传入不同的 source_srt 与 it_srt 参数")
    resolved_source_srt = source_srt if source_srt is not None else it_srt

    lang_cfg = get_language_config(source_lang)

    sub_tracks: list[tuple[Path, str, str, bool]] = [
        (bi_path, "chi", f"{lang_cfg.bilingual_suffix} (ASS)", True),
    ]
    if zh_ass is not None:
        zh_path = Path(zh_ass).resolve()
        if not zh_path.is_file():
            raise FileNotFoundError(f"纯中 ASS 字幕不存在：{zh_path}")
        sub_tracks.append((zh_path, "chi", "简体中文 (ASS)", False))
    if resolved_source_srt is not None:
        src_sub_path = Path(resolved_source_srt).resolve()
        if not src_sub_path.is_file():
            raise FileNotFoundError(f"原语 SRT 字幕不存在：{src_sub_path}")
        sub_tracks.append(
            (src_sub_path, lang_cfg.iso639_2, f"{lang_cfg.native_name} (SRT)", False)
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_binary("ffmpeg", ffmpeg_bin_dir)

    cmd: list[str] = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
    ]
    for sub_path, _, _, _ in sub_tracks:
        cmd.extend(["-i", str(sub_path)])

    cmd.extend(["-map", "0:V:0", "-map", "0:a"])
    for idx in range(len(sub_tracks)):
        cmd.extend(["-map", f"{idx + 1}:0"])

    cmd.extend(["-c", "copy"])

    for idx, (_, lang, title, is_default) in enumerate(sub_tracks):
        cmd.extend(
            [
                f"-metadata:s:s:{idx}",
                f"language={lang}",
                f"-metadata:s:s:{idx}",
                f"title={title}",
                f"-disposition:s:{idx}",
                "default" if is_default else "0",
            ]
        )

    cmd.append(str(dst))
    _run_subprocess(cmd, ffmpeg_bin_dir=ffmpeg_bin_dir)

    result: dict[str, Any] = {"output": str(dst)}
    if verify:
        ref_probe = probe_media(src, ffmpeg_bin_dir=ffmpeg_bin_dir)
        verification = verify_media_output(
            dst,
            reference_probe=ref_probe,
            expected_subtitle_count=len(sub_tracks),
            expected_default_subtitle_index=0,
            ffmpeg_bin_dir=ffmpeg_bin_dir,
        )
        result["verification"] = verification
        if not verification["ok"]:
            raise RuntimeError(f"MKV ffprobe 校验失败：{verification['errors']}")
    return result


def burn_mp4(
    video_path: str | Path,
    ass_path: str | Path,
    output_mp4: str | Path,
    *,
    encoder: str = "libx264",
    crf: int = 18,
    preset: str = "medium",
    nvenc_cq: int = 19,
    nvenc_preset: str = "p5",
    verify: bool = True,
    ffmpeg_bin_dir: Path | None = None,
) -> dict[str, Any]:
    """压制硬烧录双语字幕 MP4，支持 libx264（默认高画质）与 h264_nvenc（快速模式）。"""
    src = Path(video_path).resolve()
    ass = Path(ass_path).resolve()
    dst = Path(output_mp4).resolve()

    if not src.is_file():
        raise FileNotFoundError(f"源视频不存在：{src}")
    if not ass.is_file():
        raise FileNotFoundError(f"ASS 字幕不存在：{ass}")
    if src == dst:
        raise ValueError("禁止覆盖源视频文件，请指定独立的输出路径")
    if encoder not in {"libx264", "h264_nvenc"}:
        raise ValueError(f"不支持的编码器：{encoder}，仅支持 libx264 或 h264_nvenc")

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_binary("ffmpeg", ffmpeg_bin_dir)
    ref_probe = probe_media(src, ffmpeg_bin_dir=ffmpeg_bin_dir)
    ref_summary = summarize_probe(ref_probe)

    audio_codec = (ref_summary.get("audio") or {}).get("codec_name")
    audio_args = ["-c:a", "copy"] if audio_codec == "aac" else ["-c:a", "aac", "-b:a", "192k"]

    if encoder == "libx264":
        video_args = [
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-pix_fmt",
            "yuv420p",
        ]
    else:
        video_args = [
            "-c:v",
            "h264_nvenc",
            "-rc",
            "vbr",
            "-cq",
            str(nvenc_cq),
            "-b:v",
            "0",
            "-preset",
            nvenc_preset,
            "-pix_fmt",
            "yuv420p",
        ]

    with tempfile.TemporaryDirectory(prefix="ass_burn_") as tmp_str:
        tmp_dir = Path(tmp_str)
        safe_ass = tmp_dir / "sub.ass"
        shutil.copy2(ass, safe_ass)

        cmd = [
            str(ffmpeg),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-sn",
            "-vf",
            "ass=sub.ass",
            "-fps_mode",
            "cfr",
            *video_args,
            *audio_args,
            "-movflags",
            "+faststart",
            str(dst),
        ]
        _run_subprocess(cmd, cwd=tmp_dir, ffmpeg_bin_dir=ffmpeg_bin_dir)

    result: dict[str, Any] = {"output": str(dst), "encoder": encoder}
    if verify:
        verification = verify_media_output(
            dst,
            reference_probe=ref_probe,
            expected_subtitle_count=0,
            ffmpeg_bin_dir=ffmpeg_bin_dir,
        )
        result["verification"] = verification
        if not verification["ok"]:
            raise RuntimeError(f"MP4 ffprobe 校验失败：{verification['errors']}")
    return result
