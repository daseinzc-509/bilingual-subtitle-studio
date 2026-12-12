"""分块导出与合入工具：支持滑动上下文窗口供 Agent 进行原文纠偏与双语精译。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _safe_text(val: Any) -> str:
    """安全将字段值转为字符串，避免 JSON null（None）被误转为 'None'。"""
    return "" if val is None else str(val)


def load_json(path: str | Path) -> dict[str, Any]:
    """以 UTF-8 编码读取 JSON 文件。"""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"JSON 顶层必须为对象：{p}")
    return data


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """以 UTF-8 美化格式写入 JSON 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return p


def export_chunks(
    raw_asr_path: str | Path,
    chunks_dir: str | Path,
    *,
    chunk_size: int = 60,
    context_size: int = 3,
) -> dict[str, Any]:
    """将原始 ASR segments JSON 按有序分块导出，每块附带前后滑动上下文。"""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须大于 0：{chunk_size}")
    if context_size < 0:
        raise ValueError(f"context_size 不能为负数：{context_size}")

    raw_data = load_json(raw_asr_path)
    segments = raw_data.get("segments")
    if not isinstance(segments, list):
        raise TypeError("raw_asr JSON 缺少 segments 列表")

    out_dir = Path(chunks_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 清理旧的分块文件，避免上次更大任务残留多余 chunk_*.json
    for old in out_dir.glob("chunk_*.json"):
        old.unlink()

    total = len(segments)
    total_chunks = (total + chunk_size - 1) // chunk_size if total > 0 else 0
    chunk_files: list[str] = []

    def _compact_context(seg: dict[str, Any]) -> dict[str, Any]:
        it_val = seg.get("it") if seg.get("it") is not None else seg.get("it_raw")
        return {
            "id": seg["id"],
            "start": seg["start"],
            "end": seg["end"],
            "it": _safe_text(it_val),
        }

    for idx in range(total_chunks):
        start_i = idx * chunk_size
        end_i = min(start_i + chunk_size, total)
        slice_segs = segments[start_i:end_i]

        prev_ctx = (
            [_compact_context(s) for s in segments[max(0, start_i - context_size) : start_i]]
            if context_size > 0
            else []
        )
        next_ctx = (
            [_compact_context(s) for s in segments[end_i : min(total, end_i + context_size)]]
            if context_size > 0
            else []
        )

        items = [
            {
                "id": int(s["id"]),
                "start": round(float(s["start"]), 3),
                "end": round(float(s["end"]), 3),
                "it_raw": _safe_text(
                    s.get("it_raw") if s.get("it_raw") is not None else s.get("it")
                ),
                "it": _safe_text(
                    s.get("it") if s.get("it") is not None else s.get("it_raw")
                ),
                "zh": _safe_text(s.get("zh")),
            }
            for s in slice_segs
        ]

        chunk_name = f"chunk_{idx + 1:03d}.json"
        chunk_path = out_dir / chunk_name
        chunk_payload = {
            "chunk_index": idx + 1,
            "total_chunks": total_chunks,
            "segment_id_range": [items[0]["id"], items[-1]["id"]],
            "prev_context": prev_ctx,
            "next_context": next_ctx,
            "items": items,
        }
        save_json(chunk_path, chunk_payload)
        chunk_files.append(str(chunk_path))

    manifest = {
        "source_raw_asr": str(Path(raw_asr_path).resolve()),
        "total_segments": total,
        "chunk_size": chunk_size,
        "context_size": context_size,
        "total_chunks": total_chunks,
        "chunk_files": chunk_files,
    }
    save_json(out_dir / "manifest.json", manifest)
    return manifest


def merge_chunks(
    raw_asr_path: str | Path,
    chunks_dir: str | Path,
    output_json: str | Path,
    *,
    allow_timestamp_edit: bool = False,
    time_tolerance: float = 0.005,
) -> dict[str, Any]:
    """将 Agent 纠偏/精译后的分块 JSON 严格校验并合入统一的字幕 JSON。"""
    raw_data = load_json(raw_asr_path)
    raw_segments = raw_data.get("segments")
    if not isinstance(raw_segments, list):
        raise TypeError("raw_asr JSON 缺少 segments 列表")

    chunks_path = Path(chunks_dir).resolve()
    chunk_paths = sorted(chunks_path.glob("chunk_*.json"))
    if raw_segments and not chunk_paths:
        raise FileNotFoundError(f"分块目录中未找到任何 chunk_*.json：{chunks_path}")

    merged_by_id: dict[int, dict[str, Any]] = {}
    for cp in chunk_paths:
        chunk_data = load_json(cp)
        items = chunk_data.get("items")
        if not isinstance(items, list):
            raise TypeError(f"分块文件缺少 items 列表：{cp}")
        for item in items:
            if "id" not in item:
                raise ValueError(f"分块条目缺少 id 字段：{cp}")
            seg_id = int(item["id"])
            if seg_id in merged_by_id:
                raise ValueError(f"分块中出现重复条目 ID：{seg_id}（文件 {cp.name}）")
            merged_by_id[seg_id] = item

    raw_ids = [int(s["id"]) for s in raw_segments]
    raw_id_set = set(raw_ids)
    merged_id_set = set(merged_by_id.keys())

    missing_ids = sorted(raw_id_set - merged_id_set)
    extra_ids = sorted(merged_id_set - raw_id_set)
    if missing_ids or extra_ids:
        raise ValueError(
            f"分块合入 ID 不匹配：缺失 {missing_ids[:10]}（共 {len(missing_ids)} 条），"
            f"多余 {extra_ids[:10]}（共 {len(extra_ids)} 条）"
        )

    merged_segments: list[dict[str, Any]] = []
    for raw_seg in raw_segments:
        seg_id = int(raw_seg["id"])
        edited = merged_by_id[seg_id]

        raw_start = round(float(raw_seg["start"]), 3)
        raw_end = round(float(raw_seg["end"]), 3)
        edited_start_raw = edited.get("start")
        edited_end_raw = edited.get("end")
        edited_start = round(
            float(raw_start if edited_start_raw is None else edited_start_raw), 3
        )
        edited_end = round(
            float(raw_end if edited_end_raw is None else edited_end_raw), 3
        )

        if not allow_timestamp_edit:
            if (
                abs(edited_start - raw_start) > time_tolerance
                or abs(edited_end - raw_end) > time_tolerance
            ):
                raise ValueError(
                    f"条目 #{seg_id} 时间轴被意外修改："
                    f"原始 [{raw_start}, {raw_end}] vs 分块 [{edited_start}, {edited_end}]"
                )
            start_val, end_val = raw_start, raw_end
        else:
            if edited_start < 0 or edited_end <= edited_start:
                raise ValueError(
                    f"条目 #{seg_id} 时间轴非法：start={edited_start}, end={edited_end}"
                )
            start_val, end_val = edited_start, edited_end

        merged_segments.append(
            {
                "id": seg_id,
                "start": start_val,
                "end": end_val,
                "it_raw": _safe_text(
                    raw_seg.get("it_raw")
                    if raw_seg.get("it_raw") is not None
                    else raw_seg.get("it")
                ),
                "it": _safe_text(edited.get("it")).strip(),
                "zh": _safe_text(edited.get("zh")).strip(),
            }
        )

    merged_payload = {
        "schema_version": 1,
        "source_raw_asr": str(Path(raw_asr_path).resolve()),
        "source_audio": raw_data.get("source_audio"),
        "language": raw_data.get("language"),
        "offset_seconds": raw_data.get("offset_seconds", 0.0),
        "segment_count": len(merged_segments),
        "segments": merged_segments,
    }
    save_json(output_json, merged_payload)
    return merged_payload
