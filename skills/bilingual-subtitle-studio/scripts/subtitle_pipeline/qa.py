"""Pass 3 自动化字幕质量门禁（QA）：完整性、时间轴、漏译、字速/行宽与术语一致性校验。"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import (
    DEFAULT_ASS_STYLE,
    DEFAULT_QA_THRESHOLDS,
    AssStyleConfig,
    QaThresholds,
    get_language_config,
)
from .subtitle_io import (
    clean_it_text,
    clean_zh_text,
    visual_source_width,
    visual_zh_width,
    wrap_chinese,
    wrap_italian,
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
# 覆盖拉丁、西里尔（俄语）、希腊、日文假名与韩文音节，用于多语种漏译检测
_FOREIGN_WORD_RE = re.compile(
    r"[A-Za-zÀ-ÖØ-öø-ÿ]{2,}|[\u0400-\u052F]{2,}|[\u0370-\u03FF]{2,}|[\u3040-\u30FF]{2,}|[\uAC00-\uD7AF]{2,}"
)
# 用于空格/词边界语言（拉丁、西里尔、希腊、韩文）的术语完整词匹配，避免子串误撞
_WORD_BOUNDARY_CHARS = r"A-Za-z0-9\u00C0-\u024F\u0370-\u03FF\u0400-\u052F\u1100-\u11FF\uAC00-\uD7AF"
_WORD_BOUNDARY_CHAR_RE = re.compile(f"[{_WORD_BOUNDARY_CHARS}]")


def _safe_text(val: Any) -> str:
    """安全将字段值转为字符串，避免 JSON null（None）被误转为 'None'。"""
    return "" if val is None else str(val)


def _load_glossary_entries(glossary_path: str | Path) -> list[dict[str, Any]]:
    """加载共享术语表 glossary.json，兼容 terms 列表（source/it 字段）与简易键值映射。"""
    p = Path(glossary_path)
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    entries: list[dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get("terms"), list):
        for item in data["terms"]:
            if not isinstance(item, dict):
                continue
            src_term = item.get("source") or item.get("it")
            zh_term = item.get("zh")
            if not src_term or not zh_term:
                continue
            src_forms = [str(src_term).strip()]
            for alias in item.get("aliases", []) or []:
                if str(alias).strip():
                    src_forms.append(str(alias).strip())
            zh_forms = [str(zh_term).strip()]
            for alias in item.get("zh_aliases", []) or []:
                if str(alias).strip():
                    zh_forms.append(str(alias).strip())
            entries.append(
                {
                    "canonical_it": str(src_term).strip(),
                    "it_forms": src_forms,
                    "canonical_zh": str(zh_term).strip(),
                    "zh_forms": zh_forms,
                }
            )
    elif isinstance(data, dict):
        for k, v in data.items():
            if k == "terms":
                continue
            if isinstance(v, str) and k.strip() and v.strip():
                entries.append(
                    {
                        "canonical_it": k.strip(),
                        "it_forms": [k.strip()],
                        "canonical_zh": v.strip(),
                        "zh_forms": [v.strip()],
                    }
                )
            elif isinstance(v, list) and v:
                zh_forms = [str(x).strip() for x in v if str(x).strip()]
                if zh_forms:
                    entries.append(
                        {
                            "canonical_it": k.strip(),
                            "it_forms": [k.strip()],
                            "canonical_zh": zh_forms[0],
                            "zh_forms": zh_forms,
                        }
                    )
    else:
        raise TypeError(f"无法解析 glossary.json 格式：{p}")

    return entries


def _contains_source_term(text: str, term: str) -> bool:
    """在源语言文本中进行大小写不敏感匹配：空格分词文字按词边界匹配，日语等无空格文字按子串匹配。"""
    if not term:
        return False
    left_boundary = (
        f"(?<![{_WORD_BOUNDARY_CHARS}])" if _WORD_BOUNDARY_CHAR_RE.match(term[0]) else ""
    )
    right_boundary = (
        f"(?![{_WORD_BOUNDARY_CHARS}])" if _WORD_BOUNDARY_CHAR_RE.match(term[-1]) else ""
    )
    pattern = f"{left_boundary}{re.escape(term)}{right_boundary}"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def run_qa(
    segments: list[dict[str, Any]],
    *,
    raw_segments: list[dict[str, Any]] | None = None,
    glossary_path: str | Path | None = None,
    source_lang: str | None = None,
    thresholds: QaThresholds = DEFAULT_QA_THRESHOLDS,
    max_duration: float | None = None,
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
    strict_glossary: bool = False,
    strip_zh_trailing_punct: bool = True,
) -> dict[str, Any]:
    """执行全套字幕自动化 QA 校验，返回结构化报告（含 errors / warnings / metrics）。"""
    if max_duration is not None:
        if not math.isfinite(max_duration) or max_duration <= 0:
            raise ValueError(f"max_duration 必须为有限正数：{max_duration}")
        thresholds = replace(thresholds, max_segment_duration=float(max_duration))

    lang_cfg = get_language_config(source_lang)

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    if not segments:
        errors.append({"code": "EMPTY_SEGMENTS", "id": None, "message": "字幕条目列表为空"})

    # 1. ID 与条数 100% 匹配校验
    seen_ids: set[int] = set()
    seg_ids: list[int] = []
    for idx, seg in enumerate(segments):
        if "id" not in seg:
            errors.append(
                {"code": "MISSING_ID", "id": None, "message": f"第 {idx + 1} 条缺少 id 字段"}
            )
            continue
        seg_id = int(seg["id"])
        if seg_id in seen_ids:
            errors.append(
                {"code": "DUPLICATE_ID", "id": seg_id, "message": f"出现重复 ID：{seg_id}"}
            )
        seen_ids.add(seg_id)
        seg_ids.append(seg_id)

    if raw_segments is not None:
        raw_ids = [int(s["id"]) for s in raw_segments]
        if len(segments) != len(raw_segments):
            errors.append(
                {
                    "code": "COUNT_MISMATCH",
                    "id": None,
                    "message": f"总条数不匹配：原始 {len(raw_segments)} 条，当前 {len(segments)} 条",
                }
            )
        missing = sorted(set(raw_ids) - seen_ids)
        extra = sorted(seen_ids - set(raw_ids))
        if missing:
            errors.append(
                {
                    "code": "MISSING_IDS",
                    "id": missing[0],
                    "message": f"缺失原始条目 ID：{missing[:10]}（共 {len(missing)} 条）",
                }
            )
        if extra:
            errors.append(
                {
                    "code": "EXTRA_IDS",
                    "id": extra[0],
                    "message": f"存在多余条目 ID：{extra[:10]}（共 {len(extra)} 条）",
                }
            )
        if seg_ids != raw_ids and not missing and not extra:
            errors.append(
                {
                    "code": "ORDER_MISMATCH",
                    "id": None,
                    "message": "字幕条目 ID 顺序与原始 ASR 不一致",
                }
            )

    if glossary_path is not None:
        gp = Path(glossary_path)
        if not gp.is_file():
            raise FileNotFoundError(f"术语表文件不存在：{gp}")
        glossary_entries = _load_glossary_entries(gp)
    else:
        glossary_entries = []

    prev_end: float | None = None
    prev_id: int | None = None
    max_zh_cps_seen = 0.0
    max_duration_seen = 0.0
    glossary_hits = 0
    glossary_mismatches = 0

    # 2. 逐条检查时间轴、漏译、字速、折行与术语一致性
    for seg in segments:
        seg_id = seg.get("id")
        try:
            raw_start = seg["start"]
            raw_end = seg["end"]
            if raw_start is None or raw_end is None:
                raise TypeError("start/end 为 null")
            start = float(raw_start)
            end = float(raw_end)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(
                {
                    "code": "INVALID_TIMESTAMP",
                    "id": seg_id,
                    "message": f"时间轴字段缺失或非数值：{exc}",
                }
            )
            duration = 0.0
        else:
            duration = end - start

            if start < 0:
                errors.append(
                    {"code": "NEGATIVE_START", "id": seg_id, "message": f"开始时间为负：{start}"}
                )
            if end <= start:
                errors.append(
                    {
                        "code": "NON_POSITIVE_DURATION",
                        "id": seg_id,
                        "message": f"时间轴倒置或零时长：start={start}, end={end}",
                    }
                )
            if prev_end is not None and start + thresholds.time_tolerance < prev_end:
                errors.append(
                    {
                        "code": "TIMESTAMP_OVERLAP",
                        "id": seg_id,
                        "message": f"与前一条 #{prev_id} 时间轴重叠：prev_end={prev_end}, start={start}",
                    }
                )
            prev_end = end
            prev_id = seg_id

            max_duration_seen = max(max_duration_seen, duration)
            if duration > thresholds.max_segment_duration:
                warnings.append(
                    {
                        "code": "LONG_DURATION",
                        "id": seg_id,
                        "message": f"单条时长偏长：{duration:.2f}s（建议 <= {thresholds.max_segment_duration:.1f}s）",
                    }
                )
            elif 0 < duration < thresholds.min_segment_duration:
                warnings.append(
                    {
                        "code": "SHORT_DURATION",
                        "id": seg_id,
                        "message": f"单条时长过短：{duration:.2f}s（可能一闪而过）",
                    }
                )

        it_text = clean_it_text(_safe_text(seg.get("it")))
        zh_text = clean_zh_text(
            _safe_text(seg.get("zh")),
            strip_trailing_punct=strip_zh_trailing_punct,
        )

        if not it_text:
            errors.append({"code": "EMPTY_IT", "id": seg_id, "message": "源语言原文为空"})
        elif not lang_cfg.allow_cjk_in_source and _CJK_CHAR_RE.search(it_text):
            errors.append(
                {
                    "code": "CJK_IN_IT",
                    "id": seg_id,
                    "message": f"源语言字段误混入中文字符：{it_text}",
                }
            )

        if not zh_text:
            errors.append({"code": "EMPTY_ZH", "id": seg_id, "message": "简体中文译文为空"})
        elif (not _CJK_CHAR_RE.search(zh_text) and _FOREIGN_WORD_RE.search(zh_text)) or (
            it_text
            and _KANA_RE.search(zh_text)
            and zh_text == clean_zh_text(it_text, strip_trailing_punct=strip_zh_trailing_punct)
        ):
            errors.append(
                {
                    "code": "UNTRANSLATED_ZH",
                    "id": seg_id,
                    "message": f"中文译文疑似漏译：{zh_text}",
                }
            )

        if duration > 0 and zh_text:
            zh_cps = len(re.sub(r"\s+", "", zh_text)) / duration
            max_zh_cps_seen = max(max_zh_cps_seen, zh_cps)
            if zh_cps > thresholds.max_zh_cps:
                warnings.append(
                    {
                        "code": "HIGH_ZH_CPS",
                        "id": seg_id,
                        "message": f"中文字速偏快：{zh_cps:.1f} 字/秒（阈值 {thresholds.max_zh_cps:.1f}）",
                    }
                )

        # 智能折行与行宽检查
        if zh_text:
            zh_lines = wrap_chinese(zh_text, max_chars=style.zh_max_chars_per_line)
            if len(zh_lines) > 2:
                warnings.append(
                    {
                        "code": "ZH_TOO_MANY_LINES",
                        "id": seg_id,
                        "message": f"中文折行后超过 2 行（实际 {len(zh_lines)} 行）：{zh_text}",
                    }
                )
            for ln in zh_lines:
                w = visual_zh_width(ln)
                if w > thresholds.max_zh_line_chars:
                    warnings.append(
                        {
                            "code": "ZH_LINE_TOO_WIDE",
                            "id": seg_id,
                            "message": f"中文单行过宽（视觉宽度 {w:.1f} > {thresholds.max_zh_line_chars}）：{ln}",
                        }
                    )

        if it_text:
            it_lines = wrap_italian(it_text, max_chars=style.it_max_chars_per_line)
            if len(it_lines) > 2:
                warnings.append(
                    {
                        "code": "IT_TOO_MANY_LINES",
                        "id": seg_id,
                        "message": f"源语言折行后超过 2 行（实际 {len(it_lines)} 行）：{it_text}",
                    }
                )
            for ln in it_lines:
                w = visual_source_width(ln)
                if w > thresholds.max_it_line_chars + 1e-9:
                    warnings.append(
                        {
                            "code": "IT_LINE_TOO_WIDE",
                            "id": seg_id,
                            "message": f"源语言单行过宽（视觉宽度 {w:.1f} > {thresholds.max_it_line_chars}）：{ln}",
                        }
                    )

        # 术语表一致性检查
        if glossary_entries and it_text and zh_text:
            for entry in glossary_entries:
                matched_it = any(_contains_source_term(it_text, form) for form in entry["it_forms"])
                if not matched_it:
                    continue
                glossary_hits += 1
                matched_zh = any(zf in zh_text for zf in entry["zh_forms"])
                if not matched_zh:
                    glossary_mismatches += 1
                    issue = {
                        "code": "GLOSSARY_MISMATCH",
                        "id": seg_id,
                        "message": (
                            f"术语不一致：原文命中 '{entry['canonical_it']}'，"
                            f"译文未包含约定译名 {entry['zh_forms']}（当前：{zh_text}）"
                        ),
                    }
                    if strict_glossary:
                        errors.append(issue)
                    else:
                        warnings.append(issue)

    return {
        "ok": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "metrics": {
            "total_segments": len(segments),
            "max_zh_cps": round(max_zh_cps_seen, 2),
            "max_duration_sec": round(max_duration_seen, 3),
            "glossary_hits": glossary_hits,
            "glossary_mismatches": glossary_mismatches,
        },
        "errors": errors,
        "warnings": warnings,
    }
