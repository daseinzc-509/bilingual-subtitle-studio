"""高精度多语种离线 ASR 模块：faster-whisper (large-v3, int8_float16) + stable-ts + 词级智能重切分。"""

from __future__ import annotations

import itertools
import os
import site
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunks import export_chunks, save_json
from .config import DEFAULT_INITIAL_PROMPT
from .ffmpeg_utils import build_ffmpeg_env, probe_media


def ensure_cuda_dll_paths() -> list[str]:
    """在 Windows 下将 torch/lib 与 nvidia CUDA 运行时 DLL 目录加入搜索路径。"""
    added: list[str] = []
    if os.name != "nt":
        return added

    search_roots: list[Path] = []
    for sp in site.getsitepackages():
        search_roots.append(Path(sp))
    search_roots.append(Path(sys.prefix) / "Lib" / "site-packages")

    relative_dll_dirs = [
        Path("torch") / "lib",
        Path("nvidia") / "cublas" / "bin",
        Path("nvidia") / "cudnn" / "bin",
        Path("nvidia") / "cuda_nvrtc" / "bin",
        Path("nvidia") / "cuda_runtime" / "bin",
        Path("nvidia") / "cufft" / "bin",
    ]

    seen: set[str] = set()
    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(os.pathsep) if p]
    norm_path_set = {os.path.normcase(os.path.normpath(p)) for p in path_parts}

    for root in search_roots:
        for rel in relative_dll_dirs:
            candidate = root / rel
            if not candidate.is_dir():
                continue
            resolved = str(candidate.resolve())
            key = os.path.normcase(resolved)
            if key in seen:
                continue
            seen.add(key)
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(resolved)
            if key not in norm_path_set:
                path_parts.insert(0, resolved)
                norm_path_set.add(key)
            added.append(resolved)

    if added:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return added


def query_nvidia_vram_mib() -> float | None:
    """查询当前 GPU 已用显存（MiB），不可用时返回 None。"""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return float(first_line)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class GpuMemoryMonitor:
    """后台轻量轮询 nvidia-smi，记录 ASR 全程基线显存与峰值显存。"""

    def __init__(self, interval_sec: float = 0.25) -> None:
        self.interval_sec = interval_sec
        self.baseline_mib: float | None = None
        self.peak_mib: float | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        val = query_nvidia_vram_mib()
        self.baseline_mib = val
        self.peak_mib = val
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.interval_sec):
            val = query_nvidia_vram_mib()
            if val is not None and (self.peak_mib is None or val > self.peak_mib):
                self.peak_mib = val

    def stop(self) -> dict[str, float | None]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        final_val = query_nvidia_vram_mib()
        if final_val is not None and (self.peak_mib is None or final_val > self.peak_mib):
            self.peak_mib = final_val
        delta = (
            round(self.peak_mib - self.baseline_mib, 1)
            if self.peak_mib is not None and self.baseline_mib is not None
            else None
        )
        return {
            "baseline_vram_mib": self.baseline_mib,
            "peak_vram_mib": self.peak_mib,
            "delta_vram_mib": delta,
        }


def get_audio_duration_sec(audio_path: str | Path) -> float:
    """获取音频时长（秒），优先通过标准库 wave 读取 WAV，非 WAV 回退到 ffprobe。"""
    p = Path(audio_path).resolve()
    if p.suffix.lower() == ".wav":
        with wave.open(str(p), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate > 0 else 0.0
    probe = probe_media(p)
    return float(probe.get("format", {}).get("duration", 0.0))


@dataclass(frozen=True)
class RegroupConfig:
    """词级时间戳智能重切分参数。"""

    max_duration: float = 5.5       # 单条字幕最长时长（秒）
    max_chars: int = 92             # 单条源语言建议最大字符数
    pause_gap: float = 0.55         # 明显自然停顿切分阈值（秒）
    soft_pause_gap: float = 0.30    # 句末标点处的较短停顿切分阈值（秒）
    min_duration: float = 0.25      # 最短单条时长保护（秒）


_STRONG_PUNCT = (".", "?", "!", "…", "。", "？", "！")
_SOFT_PUNCT = (",", ";", ":", "，", "、", "；", "：")


def _join_words(words: list[dict[str, Any]]) -> str:
    """规范拼接词级转写文本，清理多余空格。"""
    raw = "".join(str(w.get("word", "")) for w in words).strip()
    if not raw:
        raw = " ".join(str(w.get("text", "")).strip() for w in words).strip()
    return " ".join(raw.split())


def _choose_split_index(
    words: list[dict[str, Any]],
    cfg: RegroupConfig,
) -> int:
    """在过长词序列中选择最佳切分点（优先强标点 > 自然停顿 > 弱标点 > 中点均衡）。"""
    n = len(words)
    if n <= 1:
        return n

    total_start = float(words[0]["start"])
    total_end = float(words[-1]["end"])
    total_dur = max(0.01, total_end - total_start)
    mid_time = total_start + total_dur / 2.0

    best_idx = n // 2
    best_score = float("inf")

    for i in range(1, n):
        left_start = float(words[0]["start"])
        left_end = float(words[i - 1]["end"])
        right_start = float(words[i]["start"])
        right_end = float(words[-1]["end"])

        left_dur = left_end - left_start
        right_dur = right_end - right_start
        if left_dur < cfg.min_duration or right_dur < cfg.min_duration:
            continue

        gap = max(0.0, right_start - left_end)
        prev_word = str(words[i - 1].get("word", "")).strip()
        time_balance = abs(left_end - mid_time) / total_dur

        score = time_balance * 2.0
        # 若左半段仍超限则施加重罚，优先保证拆出合法前缀
        if left_dur > cfg.max_duration:
            score += 4.0 + (left_dur - cfg.max_duration)
        if prev_word.endswith(_STRONG_PUNCT):
            score -= 2.5
        elif prev_word.endswith(_SOFT_PUNCT):
            score -= 1.0
        if gap >= cfg.pause_gap:
            score -= 2.0
        elif gap >= cfg.soft_pause_gap:
            score -= 0.8

        if score < best_score:
            best_score = score
            best_idx = i

    return max(1, min(best_idx, n - 1))


def _split_word_group(
    words: list[dict[str, Any]],
    cfg: RegroupConfig,
) -> list[list[dict[str, Any]]]:
    """递归将超出 max_duration 或 max_chars 的词组切分为自然、均衡的字幕块。"""
    if not words:
        return []

    dur = float(words[-1]["end"]) - float(words[0]["start"])
    text = _join_words(words)
    if (dur <= cfg.max_duration and len(text) <= cfg.max_chars) or len(words) <= 1:
        return [words]

    split_idx = _choose_split_index(words, cfg)
    left = words[:split_idx]
    right = words[split_idx:]
    if not left or not right:
        return [words]

    return _split_word_group(left, cfg) + _split_word_group(right, cfg)


def regroup_word_segments(
    raw_segments: list[dict[str, Any]],
    *,
    offset_seconds: float = 0.0,
    cfg: RegroupConfig = RegroupConfig(),
) -> list[dict[str, Any]]:
    """基于词级时间戳按停顿、标点与最长时长（默认 <=5.5s）智能重切分，并消除重叠。"""
    if offset_seconds < 0:
        raise ValueError(f"offset_seconds 不能为负数：{offset_seconds}")

    # 将连续含 words 的段与不含 words 的兜底段分开收集，避免跨兜底段错误粘连
    word_runs: list[list[dict[str, Any]]] = []
    current_run: list[dict[str, Any]] = []
    fallback_segments: list[dict[str, Any]] = []

    for seg in raw_segments:
        words = seg.get("words") or []
        if words:
            for w in words:
                text = str(w.get("word", "")).strip()
                if not text:
                    continue
                ws = max(0.0, float(w["start"]))
                we = max(ws, float(w["end"]))
                current_run.append(
                    {
                        "word": str(w.get("word", "")),
                        "start": ws,
                        "end": we,
                        "probability": w.get("probability"),
                    }
                )
        else:
            if current_run:
                word_runs.append(current_run)
                current_run = []
            text = str(seg.get("text", "")).strip()
            if text:
                seg_start = max(0.0, float(seg["start"]))
                fallback_segments.append(
                    {
                        "start": seg_start,
                        "end": max(seg_start + 0.05, float(seg["end"])),
                        "text": text,
                        "words": [],
                    }
                )
    if current_run:
        word_runs.append(current_run)

    grouped_chunks: list[dict[str, Any]] = []

    for run_words in word_runs:
        # 对可能乱序的词级时间戳排序，保证后续停顿与时长计算严格单调
        run_words.sort(key=lambda item: (item["start"], item["end"]))

        # 1. 先按明显停顿与句末强标点粗切为自然意群
        natural_groups: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = [run_words[0]]
        for prev_w, cur_w in itertools.pairwise(run_words):
            gap = cur_w["start"] - prev_w["end"]
            prev_text = str(prev_w["word"]).strip()
            cur_dur = prev_w["end"] - current[0]["start"]

            should_break = gap >= cfg.pause_gap or (
                prev_text.endswith(_STRONG_PUNCT)
                and (gap >= cfg.soft_pause_gap or cur_dur >= 2.2)
            )

            if should_break:
                natural_groups.append(current)
                current = [cur_w]
            else:
                current.append(cur_w)
        if current:
            natural_groups.append(current)

        # 2. 对超过 max_duration 或 max_chars 的意群执行均衡细分
        for group in natural_groups:
            for sub in _split_word_group(group, cfg):
                text = _join_words(sub)
                if not text:
                    continue
                start = min(float(w["start"]) for w in sub)
                end = max(start + 0.05, max(float(w["end"]) for w in sub))
                grouped_chunks.append(
                    {
                        "start": start,
                        "end": end,
                        "text": text,
                        "words": sub,
                    }
                )

    grouped_chunks.extend(fallback_segments)
    grouped_chunks.sort(key=lambda item: (item["start"], item["end"]))

    # 3. 加上时间偏移并保证严格单调、零重叠、正时长
    final_segments: list[dict[str, Any]] = []
    prev_end = 0.0
    for idx, chunk in enumerate(grouped_chunks, start=1):
        start = round(max(0.0, chunk["start"] + offset_seconds), 3)
        end = round(max(start + 0.05, chunk["end"] + offset_seconds), 3)
        if final_segments and start < prev_end:
            start = prev_end
            if end <= start:
                end = round(start + 0.05, 3)
        prev_end = end

        words_shifted = [
            {
                "word": w["word"],
                "start": round(max(0.0, float(w["start"]) + offset_seconds), 3),
                "end": round(max(0.0, float(w["end"]) + offset_seconds), 3),
                **(
                    {"probability": round(float(w["probability"]), 4)}
                    if w.get("probability") is not None
                    else {}
                ),
            }
            for w in chunk["words"]
        ]

        final_segments.append(
            {
                "id": idx,
                "start": start,
                "end": end,
                "it_raw": chunk["text"],
                "it": chunk["text"],
                "zh": "",
                "words": words_shifted,
            }
        )

    return final_segments


def run_asr(
    audio_path: str | Path,
    output_raw_json: str | Path,
    *,
    chunks_dir: str | Path | None = None,
    chunk_size: int = 60,
    context_size: int = 3,
    model_name: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "int8_float16",
    language: str | None = None,
    initial_prompt: str = DEFAULT_INITIAL_PROMPT,
    offset_seconds: float = 0.0,
    max_duration: float = 5.5,
    max_chars: int = 92,
    pause_gap: float = 0.55,
    vad: bool = True,
    vad_threshold: float = 0.35,
    vad_filter: bool = False,
    beam_size: int = 5,
) -> dict[str, Any]:
    """执行 faster-whisper + stable-ts 高精度离线转写，记录显存与耗时并输出分块 JSON。"""
    src_audio = Path(audio_path).resolve()
    if not src_audio.is_file():
        raise FileNotFoundError(f"输入音频文件不存在：{src_audio}")

    # 确保 FFmpeg 在 PATH 中，同时注册 Windows CUDA DLL 路径
    os.environ["PATH"] = build_ffmpeg_env()["PATH"]
    added_dll_dirs = ensure_cuda_dll_paths()

    resolved_language: str | None = None
    if language is not None:
        cleaned_lang = language.strip().lower().replace("_", "-")
        if cleaned_lang and cleaned_lang != "auto":
            # faster-whisper 仅接受主语言码（如 en/ja），剥离 en-US 等区域后缀
            resolved_language = cleaned_lang.split("-", 1)[0]

    cleaned_prompt = initial_prompt.strip() if initial_prompt else ""

    audio_duration = get_audio_duration_sec(src_audio)
    monitor = GpuMemoryMonitor(interval_sec=0.2)
    monitor.start()
    t0 = time.perf_counter()

    try:
        import stable_whisper

        model = stable_whisper.load_faster_whisper(
            model_name,
            device=device,
            compute_type=compute_type,
        )
        t_loaded = time.perf_counter()

        transcribe_kwargs: dict[str, Any] = {
            "task": "transcribe",
            "condition_on_previous_text": False,
            "vad": vad,
            "vad_threshold": vad_threshold,
            "word_timestamps": True,
            "beam_size": beam_size,
            "regroup": False,
        }
        # 仅在提供非空引导词时传 initial_prompt，避免 faster-whisper 将空串编码为空格 token 注入 <|startofprev|>
        if cleaned_prompt:
            transcribe_kwargs["initial_prompt"] = cleaned_prompt
        if resolved_language is not None:
            transcribe_kwargs["language"] = resolved_language
        if vad_filter:
            transcribe_kwargs["vad_filter"] = True
            transcribe_kwargs["vad_parameters"] = {"threshold": vad_threshold}

        result = model.transcribe(str(src_audio), **transcribe_kwargs)
        t_done = time.perf_counter()
    finally:
        vram_stats = monitor.stop()

    raw_dict = result.to_dict()
    raw_segments = raw_dict.get("segments", [])
    detected_language = resolved_language or raw_dict.get("language")
    regroup_cfg = RegroupConfig(
        max_duration=max_duration,
        max_chars=max_chars,
        pause_gap=pause_gap,
    )
    segments = regroup_word_segments(
        raw_segments,
        offset_seconds=offset_seconds,
        cfg=regroup_cfg,
    )

    total_elapsed = t_done - t0
    transcribe_elapsed = t_done - t_loaded
    rtf = transcribe_elapsed / audio_duration if audio_duration > 0 else 0.0

    payload: dict[str, Any] = {
        "schema_version": 1,
        "source_audio": str(src_audio),
        "offset_seconds": round(float(offset_seconds), 3),
        "model": model_name,
        "device": device,
        "compute_type": compute_type,
        "language": detected_language,
        "vad": vad,
        "vad_threshold": vad_threshold,
        "vad_filter": vad_filter,
        "condition_on_previous_text": False,
        "initial_prompt": cleaned_prompt,
        "regroup": {
            "max_duration": max_duration,
            "max_chars": max_chars,
            "pause_gap": pause_gap,
        },
        "metrics": {
            "audio_duration_sec": round(audio_duration, 3),
            "model_load_sec": round(t_loaded - t0, 3),
            "transcribe_sec": round(transcribe_elapsed, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "rtf": round(rtf, 4),
            "baseline_vram_mib": vram_stats["baseline_vram_mib"],
            "peak_vram_mib": vram_stats["peak_vram_mib"],
            "delta_vram_mib": vram_stats["delta_vram_mib"],
            "raw_segment_count": len(raw_segments),
            "segment_count": len(segments),
            "added_cuda_dll_dirs": added_dll_dirs,
        },
        "segments": segments,
    }

    saved_raw = save_json(output_raw_json, payload)
    chunk_manifest = None
    if chunks_dir is not None:
        chunk_manifest = export_chunks(
            saved_raw,
            chunks_dir,
            chunk_size=chunk_size,
            context_size=context_size,
        )

    return {
        "raw_asr_json": str(saved_raw),
        "chunk_manifest": chunk_manifest,
        "metrics": payload["metrics"],
        "segments": segments,
    }
