"""字幕排版与导出模块：双语智能折行、标点规整、SRT（双语/纯中/原语）与 720p ASS 导出。"""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Any

from .config import DEFAULT_ASS_STYLE, AssStyleConfig, get_language_config

# 中文句末可清理的多余标点（保留问号、感叹号、省略号、引号、书名号）
_ZH_TRAILING_PUNCT_RE = re.compile(r"[。，；、,;]+$")
_ZH_ELLIPSIS_GUARD_RE = re.compile(r"(?:\.{3}|…{1,2})$")
_ZH_BREAK_CHARS = set("，、；：？！— ")
_ZH_NO_LINE_START = set("，。、；：？！）》」』”’.,;:?!)ーっゃゅょッャュョ")
_ZH_NO_LINE_END = set("“‘「『《（([")
_NOSPACE_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")


def _safe_text(val: Any) -> str:
    """安全将字段值转为字符串，避免 JSON null（None）被误转为 'None'。"""
    return "" if val is None else str(val)


def format_srt_timestamp(seconds: float) -> str:
    """将秒数格式化为 SRT 时间戳 HH:MM:SS,mmm（基于整数毫秒避免进位溢出）。"""
    if seconds < 0:
        raise ValueError(f"时间戳不能为负数：{seconds}")
    total_ms = round(seconds * 1000)
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_ass_timestamp(seconds: float) -> str:
    """将秒数格式化为 ASS 时间戳 H:MM:SS.cc（基于整数厘秒避免进位溢出）。"""
    if seconds < 0:
        raise ValueError(f"时间戳不能为负数：{seconds}")
    total_cs = round(seconds * 100)
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def clean_zh_text(text: str, *, strip_trailing_punct: bool = True) -> str:
    """规整中文字幕文本：合并多余空白，可选去除句末多余句号/逗号。"""
    cleaned = re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()
    if not cleaned:
        return ""
    if strip_trailing_punct and not _ZH_ELLIPSIS_GUARD_RE.search(cleaned):
        cleaned = _ZH_TRAILING_PUNCT_RE.sub("", cleaned).strip()
        # 若句末是单个英文句点（非省略号），也去除
        if cleaned.endswith(".") and not cleaned.endswith(".."):
            cleaned = cleaned[:-1].strip()
    return cleaned


def clean_it_text(text: str) -> str:
    """规整外语（原语）字幕文本：合并多余换行与空格。"""
    return re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()


clean_source_text = clean_it_text


def visual_zh_width(text: str) -> float:
    """估算中英混排的视觉全角字符宽度（中文=1.0，ASCII=0.55）。"""
    width = 0.0
    for ch in text:
        if ord(ch) < 128:
            width += 0.55
        else:
            width += 1.0
    return width


def visual_source_width(text: str) -> float:
    """估算源语言字幕的视觉半角等效宽度（拉丁/西里尔=1.0，东亚全角字符=1.8）。"""
    width = 0.0
    for ch in text:
        if unicodedata.east_asian_width(ch) in {"W", "F"}:
            width += 1.8
        else:
            width += 1.0
    return width


def _find_best_zh_split(text: str) -> int:
    """在中点附近寻找最自然的中文断行索引（优先标点/空格，避开行首禁则符号）。"""
    n = len(text)
    if n <= 1:
        return n

    total_w = visual_zh_width(text)
    target_w = total_w / 2.0

    # 预计算前缀视觉宽度
    prefix_w = [0.0] * (n + 1)
    for i, ch in enumerate(text, start=1):
        prefix_w[i] = prefix_w[i - 1] + (0.55 if ord(ch) < 128 else 1.0)

    best_idx = n // 2
    best_score = float("inf")

    for i in range(1, n):
        # 避免把行首禁则标点放到第二行开头，也避免开引号/左括号留在第一行末尾
        if text[i] in _ZH_NO_LINE_START or text[i - 1] in _ZH_NO_LINE_END:
            continue
        # 避免把连续 ASCII 单词/数字从中间截断
        if (
            ord(text[i - 1]) < 128
            and ord(text[i]) < 128
            and text[i - 1].isalnum()
            and text[i].isalnum()
        ):
            continue

        dist = abs(prefix_w[i] - target_w)
        # 在标点或空格后断行给予明显奖励
        bonus = -2.2 if text[i - 1] in _ZH_BREAK_CHARS else 0.0
        score = dist + bonus
        if score < best_score:
            best_score = score
            best_idx = i

    return best_idx


def wrap_chinese(text: str, max_chars: int = 24) -> list[str]:
    """智能中文折行：尽量保持两行视觉均衡，优先在语义标点处断开。"""
    cleaned = clean_zh_text(text, strip_trailing_punct=False)
    if not cleaned:
        return []
    if max_chars <= 0 or visual_zh_width(cleaned) <= max_chars:
        return [cleaned]

    split_idx = _find_best_zh_split(cleaned)
    left = cleaned[:split_idx].strip()
    right = cleaned[split_idx:].strip()

    if not left or not right:
        return [cleaned]

    lines: list[str] = []
    if visual_zh_width(left) > max_chars and len(left) > 4:
        lines.extend(wrap_chinese(left, max_chars=max_chars))
    else:
        lines.append(left)

    if visual_zh_width(right) > max_chars and len(right) > 4:
        lines.extend(wrap_chinese(right, max_chars=max_chars))
    else:
        lines.append(right)

    return [ln for ln in lines if ln]


def _find_best_cjk_source_split(text: str) -> int:
    """在无空格东亚源语言（如日语）中点附近寻找最自然断行点，兼顾标点与禁则。"""
    n = len(text)
    if n <= 1:
        return n

    prefix_w = [0.0] * (n + 1)
    for i, ch in enumerate(text, start=1):
        prefix_w[i] = prefix_w[i - 1] + (1.8 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1.0)
    target_w = prefix_w[n] / 2.0

    best_idx = n // 2
    best_score = float("inf")
    for i in range(1, n):
        if text[i] in _ZH_NO_LINE_START or text[i - 1] in _ZH_NO_LINE_END:
            continue
        if (
            ord(text[i - 1]) < 128
            and ord(text[i]) < 128
            and text[i - 1].isalnum()
            and text[i].isalnum()
        ):
            continue
        dist = abs(prefix_w[i] - target_w)
        bonus = -4.0 if text[i - 1] in _ZH_BREAK_CHARS or text[i - 1] == "。" else 0.0
        score = dist + bonus
        if score < best_score:
            best_score = score
            best_idx = i
    return best_idx


def _wrap_nospace_source(text: str, max_chars: int) -> list[str]:
    """针对日语等无空格源语言执行视觉宽度均衡折行。"""
    cleaned = clean_it_text(text)
    if not cleaned:
        return []
    if max_chars <= 0 or visual_source_width(cleaned) <= max_chars:
        return [cleaned]

    split_idx = _find_best_cjk_source_split(cleaned)
    left = cleaned[:split_idx].strip()
    right = cleaned[split_idx:].strip()
    if not left or not right:
        return [cleaned]

    lines: list[str] = []
    if visual_source_width(left) > max_chars and len(left) > 4:
        lines.extend(_wrap_nospace_source(left, max_chars=max_chars))
    else:
        lines.append(left)

    if visual_source_width(right) > max_chars and len(right) > 4:
        lines.extend(_wrap_nospace_source(right, max_chars=max_chars))
    else:
        lines.append(right)
    return [ln for ln in lines if ln]


def wrap_italian(text: str, max_chars: int = 58) -> list[str]:
    """智能外语（原语）折行：空格分词语言按词边界均衡折行，无空格语言（如日语）按视觉宽度自然折行。"""
    cleaned = clean_it_text(text)
    if not cleaned:
        return []
    if max_chars <= 0 or visual_source_width(cleaned) <= max_chars:
        return [cleaned]

    words = cleaned.split(" ")
    if len(words) == 1:
        if _NOSPACE_SCRIPT_RE.search(cleaned):
            return _wrap_nospace_source(cleaned, max_chars=max_chars)
        return [cleaned]

    total_w = visual_source_width(cleaned)
    target_lines = max(2, math.ceil(total_w / max_chars))
    if target_lines == 2:
        word_widths = [visual_source_width(w) for w in words]
        best_pos = 1
        best_diff = float("inf")
        running = 0.0
        for idx in range(1, len(words)):
            running += word_widths[idx - 1] + (1.0 if idx > 1 else 0.0)
            left_w = running
            right_w = total_w - running - 1.0
            if left_w <= max_chars + 1e-9 and right_w <= max_chars + 1e-9:
                diff = abs(left_w - right_w)
                if words[idx - 1][-1:] in {",", ";", ":", ".", "?", "!", "、", "。", "，", "？", "！"}:
                    diff -= 4.0
                if diff < best_diff:
                    best_diff = diff
                    best_pos = idx
        left = " ".join(words[:best_pos])
        right = " ".join(words[best_pos:])
        if (
            visual_source_width(left) <= max_chars + 1e-9
            and visual_source_width(right) <= max_chars + 1e-9
        ):
            return [left, right]

    # 兜底贪心按词换行；若单个超长词属于无空格脚本（如含少量空格的日语），再做字符级自然折行
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if visual_source_width(candidate) <= max_chars + 1e-9:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    final_lines: list[str] = []
    for ln in lines:
        if visual_source_width(ln) > max_chars + 1e-9 and _NOSPACE_SCRIPT_RE.search(ln):
            final_lines.extend(_wrap_nospace_source(ln, max_chars=max_chars))
        else:
            final_lines.append(ln)
    return final_lines


wrap_source_text = wrap_italian


def escape_ass_text(text: str) -> str:
    """转义普通字幕文本中的 ASS 特殊字符，防止误触发换行或覆写标签。"""
    # 先在反斜杠后插入零宽无断空格 U+2060 阻断 \N/\n/\h 控制序列，再转义花括号
    safe = text.replace("\\", "\\\u2060")
    safe = safe.replace("{", r"\{").replace("}", r"\}")
    return safe


def _build_ass_header(
    style: AssStyleConfig,
    *,
    title: str,
    include_it_style: bool,
) -> str:
    safe_title = re.sub(r"[\r\n]+", " ", title).strip() or "Bilingual Subtitles"
    lines = [
        "[Script Info]",
        f"Title: {safe_title}",
        "ScriptType: v4.00+",
        f"PlayResX: {style.play_res_x}",
        f"PlayResY: {style.play_res_y}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: ZH,{style.font_name},{style.zh_font_size},"
            f"{style.zh_primary_colour},&H000000FF,"
            f"{style.zh_outline_colour},{style.zh_back_colour},"
            f"{style.zh_bold},0,0,0,100,100,0,0,1,"
            f"{style.zh_outline:.1f},{style.zh_shadow:.1f},"
            f"{style.alignment},{style.margin_l},{style.margin_r},{style.margin_v},1"
        ),
    ]
    if include_it_style:
        lines.append(
            f"Style: IT,{style.font_name},{style.it_font_size},"
            f"{style.it_primary_colour},&H000000FF,"
            f"{style.it_outline_colour},{style.it_back_colour},"
            f"{style.it_bold},0,0,0,100,100,0,0,1,"
            f"{style.it_outline:.1f},{style.it_shadow:.1f},"
            f"{style.alignment},{style.margin_l},{style.margin_r},{style.margin_v},1"
        )
    lines.extend(
        [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    return "\n".join(lines)


def render_ass_content(
    segments: list[dict[str, Any]],
    *,
    mode: str = "bilingual",
    title: str = "Bilingual Subtitles",
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
    strip_zh_trailing_punct: bool = True,
) -> str:
    """生成 720p 抗高亮背景精排 ASS 文本（支持 bilingual 与 zh 模式）。"""
    if mode not in {"bilingual", "zh"}:
        raise ValueError(f"ASS 模式仅支持 bilingual 或 zh：{mode}")

    header = _build_ass_header(
        style,
        title=title,
        include_it_style=(mode == "bilingual"),
    )
    events: list[str] = []

    for seg in segments:
        start_ts = format_ass_timestamp(float(seg["start"]))
        end_ts = format_ass_timestamp(float(seg["end"]))
        zh_clean = clean_zh_text(
            _safe_text(seg.get("zh")),
            strip_trailing_punct=strip_zh_trailing_punct,
        )
        it_clean = clean_it_text(_safe_text(seg.get("it")))

        zh_lines = [
            escape_ass_text(ln)
            for ln in wrap_chinese(zh_clean, max_chars=style.zh_max_chars_per_line)
        ]
        zh_rendered = r"\N".join(zh_lines)

        if mode == "zh":
            if not zh_rendered:
                continue
            text_payload = zh_rendered
        else:
            it_lines = [
                escape_ass_text(ln)
                for ln in wrap_italian(it_clean, max_chars=style.it_max_chars_per_line)
            ]
            it_rendered = r"\N".join(it_lines)
            if zh_rendered and it_rendered:
                text_payload = rf"{zh_rendered}\N{{\rIT}}{it_rendered}"
            elif zh_rendered:
                text_payload = zh_rendered
            elif it_rendered:
                text_payload = rf"{{\rIT}}{it_rendered}"
            else:
                continue

        events.append(
            f"Dialogue: 0,{start_ts},{end_ts},ZH,,0,0,0,,{text_payload}"
        )

    return header + "\n" + "\n".join(events) + "\n"


def render_srt_content(
    segments: list[dict[str, Any]],
    *,
    mode: str = "bilingual",
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
    strip_zh_trailing_punct: bool = True,
) -> str:
    """生成标准 SRT 文本（支持 bilingual / zh / source / it 模式）。"""
    if mode not in {"bilingual", "zh", "source", "it"}:
        raise ValueError(f"SRT 模式仅支持 bilingual / zh / source / it：{mode}")

    blocks: list[str] = []
    seq = 1
    for seg in segments:
        start_ts = format_srt_timestamp(float(seg["start"]))
        end_ts = format_srt_timestamp(float(seg["end"]))
        zh_clean = clean_zh_text(
            _safe_text(seg.get("zh")),
            strip_trailing_punct=strip_zh_trailing_punct,
        )
        it_clean = clean_it_text(_safe_text(seg.get("it")))

        lines: list[str] = []
        if mode in {"bilingual", "zh"} and zh_clean:
            lines.extend(wrap_chinese(zh_clean, max_chars=style.zh_max_chars_per_line))
        if mode in {"bilingual", "source", "it"} and it_clean:
            lines.extend(wrap_italian(it_clean, max_chars=style.it_max_chars_per_line))

        if not lines:
            continue

        blocks.append(f"{seq}\n{start_ts} --> {end_ts}\n" + "\n".join(lines))
        seq += 1

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_subtitle_bundle(
    segments: list[dict[str, Any]],
    output_dir: str | Path,
    basename: str,
    *,
    title: str | None = None,
    source_lang: str | None = None,
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
    strip_zh_trailing_punct: bool = True,
) -> dict[str, Path]:
    """一次性导出完整字幕套件（双语/纯中 ASS + 双语/纯中/原语 SRT）。"""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_title = title or basename
    lang_cfg = get_language_config(source_lang)

    outputs: dict[str, Path] = {
        "bilingual_ass": out_dir / f"{basename}_{lang_cfg.bilingual_suffix}.ass",
        "zh_ass": out_dir / f"{basename}_简体中文.ass",
        "bilingual_srt": out_dir / f"{basename}_{lang_cfg.bilingual_suffix}.srt",
        "zh_srt": out_dir / f"{basename}_简体中文.srt",
        "source_srt": out_dir / f"{basename}_{lang_cfg.source_suffix}.srt",
    }

    outputs["bilingual_ass"].write_text(
        render_ass_content(
            segments,
            mode="bilingual",
            title=doc_title,
            style=style,
            strip_zh_trailing_punct=strip_zh_trailing_punct,
        ),
        encoding="utf-8",
    )
    outputs["zh_ass"].write_text(
        render_ass_content(
            segments,
            mode="zh",
            title=doc_title,
            style=style,
            strip_zh_trailing_punct=strip_zh_trailing_punct,
        ),
        encoding="utf-8",
    )
    outputs["bilingual_srt"].write_text(
        render_srt_content(
            segments,
            mode="bilingual",
            style=style,
            strip_zh_trailing_punct=strip_zh_trailing_punct,
        ),
        encoding="utf-8",
    )
    outputs["zh_srt"].write_text(
        render_srt_content(
            segments,
            mode="zh",
            style=style,
            strip_zh_trailing_punct=strip_zh_trailing_punct,
        ),
        encoding="utf-8",
    )
    outputs["source_srt"].write_text(
        render_srt_content(
            segments,
            mode="source",
            style=style,
            strip_zh_trailing_punct=strip_zh_trailing_punct,
        ),
        encoding="utf-8",
    )
    return outputs
