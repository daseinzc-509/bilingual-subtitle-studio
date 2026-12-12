"""字幕节奏优化模块：相邻碎片短句智能合并 + 专业缓读延留（Lead-in / Gap Bridging / Trailing Hold）。"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .chunks import load_json, save_json
from .config import (
    DEFAULT_ASS_STYLE,
    DEFAULT_QA_THRESHOLDS,
    AssStyleConfig,
    QaThresholds,
)
from .subtitle_io import (
    clean_it_text,
    clean_zh_text,
    visual_source_width,
    visual_zh_width,
    wrap_chinese,
    wrap_italian,
)

# 中文句末已有标点（拼接时无需再补标点）
_ZH_EXISTING_END_PUNCT = set("，。、；：？！—…,.;:?!")
# 中文开首冗余标点（防止拼接后出现双标点）
_ZH_LEADING_REDUNDANT_PUNCT = set("，。、；：,.;:")
# 中文明显未完结的截断词尾（避免把“存在/温和/行为”等正常名词结尾误判为截断介词）
_ZH_INCOMPLETE_TAILS = (
    "的",
    "地",
    "得",
    "之",
    "把",
    "被",
    "将",
    "与",
    "让",
    "使",
    "更",
    "最",
    "很",
    "十分",
    "非常",
    "能够",
    "可以",
    "应该",
    "必须",
    "已经",
    "正在",
    "将要",
    "轻松",
    "永生",
    "足有",
    "高达",
    "约为",
    "长达",
    "宽达",
    "深达",
    "重达",
    "超过",
    "接近",
    "来自",
    "位于",
    "属于",
    "对于",
    "关于",
    "由于",
    "成为",
    "变成",
    "叫做",
    "称为",
    "以及",
    "或者",
    "还是",
    "出了",
    "到了",
    "成了",
    "起了",
    "住了",
    "下了",
    "上了",
    "进了",
    "走了",
    "来了",
    "去了",
    "过了",
    "给了",
    "带来",
)
# 右侧以破折号/省略号开头时直接拼接，不在前面叠加逗号
_ZH_LEADING_CONNECTOR_PUNCT = ("—", "…")
# 右侧为极短独立疑问/应答词（即使仅 2 字且原语无标点，仍应与前句逗号隔开）
_ZH_SHORT_STANDALONE_WORDS = (
    "为何",
    "为什么",
    "真的",
    "是的",
    "对吧",
    "对吗",
    "好吗",
    "是吗",
    "不过",
    "然而",
    "可是",
    "但是",
    "当然",
    "其实",
    "所以",
    "因此",
    "于是",
    "然后",
    "接着",
    "另外",
    "此外",
    "而且",
    "并且",
    "同时",
    "否则",
    "好了",
    "行吧",
)
# 后句开头为强粘着助词/谓语接续词（在原语无标点截断时直接连读，不插逗号）
_ZH_ATTACH_STARTERS = (
    "在",
    "是",
    "的",
    "地",
    "得",
    "了",
    "着",
    "过",
    "之间",
    "之中",
    "之上",
    "之下",
    "之内",
    "之外",
)
# 当原语无标点截断时，若后句中文以这些连接/转折词开头，则补逗号避免生硬粘连
_ZH_CLAUSE_STARTERS = (
    "但",
    "不过",
    "然而",
    "可是",
    "只是",
    "所以",
    "因此",
    "于是",
    "然后",
    "接着",
    "随后",
    "其实",
    "而且",
    "并且",
    "同时",
    "另外",
    "此外",
    "否则",
    "哪怕",
    "即便",
    "即使",
    "虽然",
    "如果",
    "要是",
    "只要",
    "只有",
    "因为",
    "由于",
    "那",
    "那么",
    "这就",
    "这也",
    "却",
)
_TRAILING_QUOTE_CHARS = "\"'”’」』》）)]»"
_WHITESPACE_RE = re.compile(r"\s+")
_ZH_CLAUSE_SPLIT_RE = re.compile(r"[，。；：？！—…]+")
_NOSPACE_JOIN_CHAR_RE = re.compile(r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")


@dataclass(frozen=True)
class PacingConfig:
    """字幕节奏优化参数配置（碎片合并 + 缓读延留 + 强不变量）。"""

    # 1. 相邻碎片短句智能合并参数
    enable_merge: bool = True
    merge_short_threshold: float = 2.2   # 至少一条时长 < 2.2s 才考虑合并
    merge_max_gap: float = 0.45          # 句间间隔 <= 0.45s
    merge_max_duration: float = 7.2      # 合并后总时长 <= 7.2s
    merge_max_zh_chars: int = 32         # 合并后中文字数 <= 32
    merge_max_it_chars: int = 108        # 合并后外语字符数 <= 108
    enforce_two_line_wrap: bool = True   # 确保合并后双语均不超过 2 行

    # 2. 专业缓读延留参数
    lead_in_min_gap: float = 0.25        # gap_prev > 0.25s 时触发提前入画
    lead_in_max: float = 0.12            # 最大提前量 0.12s
    lead_in_keep_gap: float = 0.10       # 提前后与前条至少留 0.10s
    bridge_min_gap: float = 0.04         # 消除微短闪黑下限
    bridge_max_gap: float = 0.40         # 消除微短闪黑上限
    bridge_target_gap: float = 0.04      # 桥接后距下一条留 0.04s
    hold_max: float = 0.80               # 常规句尾延留上限 +0.80s
    hold_keep_gap: float = 0.12          # 常规延留后距下一条至少留 0.12s
    short_target_duration: float = 2.2   # 短句目标停留时长
    short_hold_max: float = 1.2          # 短句延留最大增幅
    short_hold_keep_gap: float = 0.15    # 短句延留距下一条至少留 0.15s
    max_paced_duration: float = 7.5      # 延留后单条建议上限（避免触发长时长告警）

    # 3. 强不变量保护参数
    min_gap: float = 0.03                # 相邻两条最小安全间隙（秒）
    min_duration: float = 0.25           # 强制分离零间隙时的最小保护时长（秒）

    def __post_init__(self) -> None:
        float_positive = (
            ("merge_short_threshold", self.merge_short_threshold),
            ("merge_max_duration", self.merge_max_duration),
            ("max_paced_duration", self.max_paced_duration),
            ("min_duration", self.min_duration),
        )
        for name, val in float_positive:
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"PacingConfig.{name} 必须为有限正数：{val}")

        float_non_negative = (
            ("merge_max_gap", self.merge_max_gap),
            ("lead_in_min_gap", self.lead_in_min_gap),
            ("lead_in_max", self.lead_in_max),
            ("lead_in_keep_gap", self.lead_in_keep_gap),
            ("bridge_min_gap", self.bridge_min_gap),
            ("bridge_max_gap", self.bridge_max_gap),
            ("bridge_target_gap", self.bridge_target_gap),
            ("hold_max", self.hold_max),
            ("hold_keep_gap", self.hold_keep_gap),
            ("short_target_duration", self.short_target_duration),
            ("short_hold_max", self.short_hold_max),
            ("short_hold_keep_gap", self.short_hold_keep_gap),
            ("min_gap", self.min_gap),
        )
        for name, val in float_non_negative:
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"PacingConfig.{name} 必须为有限非负数：{val}")

        if self.merge_max_zh_chars <= 0 or self.merge_max_it_chars <= 0:
            raise ValueError("merge_max_zh_chars 与 merge_max_it_chars 必须大于 0")
        if self.bridge_min_gap > self.bridge_max_gap:
            raise ValueError(
                f"bridge_min_gap ({self.bridge_min_gap}) 不能大于 bridge_max_gap ({self.bridge_max_gap})"
            )


DEFAULT_PACING_CONFIG = PacingConfig()


def _validate_segment_times(start: float, end: float, seg_id: Any) -> None:
    """校验单条字幕时间戳为有限数值且满足 0 <= start < end。"""
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
        raise ValueError(f"条目 #{seg_id} 时间轴非法：start={start}, end={end}")


def _safe_text(val: Any) -> str:
    """安全将字段值转为字符串，避免 JSON null（None）被误转为 'None'。"""
    return "" if val is None else str(val)


def _count_zh_chars(text: str) -> int:
    """统计中文有效字符数（去除空白，与 QA 口径一致）。"""
    return len(_WHITESPACE_RE.sub("", text))


def _ends_with_question(it_text: str, zh_text: str = "") -> bool:
    """判断条目是否以问号结尾（用于阻断提问与回答被误合并）。"""
    it_core = it_text.strip().rstrip(_TRAILING_QUOTE_CHARS)
    if it_core.endswith(("?", "？")):
        return True
    zh_core = zh_text.strip().rstrip(_TRAILING_QUOTE_CHARS)
    return zh_core.endswith(("？", "?"))


def _it_ending_kind(it_text: str) -> str:
    """识别源语言前句结尾标点类型：sentence / colon / pause / ellipsis / none。"""
    core = it_text.strip().rstrip(_TRAILING_QUOTE_CHARS)
    if not core:
        return "none"
    if core.endswith(("...", "…")):
        return "ellipsis"
    last = core[-1]
    if last in ".!。！":
        return "sentence"
    if last in ":：":
        return "colon"
    if last in ",;，、；":
        return "pause"
    return "none"


def join_italian_texts(left: str, right: str) -> str:
    """稳健拼接两段外语文本：拉丁/西里尔/韩语用空格衔接，日语等无空格文字无缝拼接。"""
    a = clean_it_text(left)
    b = clean_it_text(right)
    if not a:
        return b
    if not b:
        return a

    # 若右侧异常以独立标点开头，避免出现 'word , next' 或重复标点
    if b[0] in ",.;:!?、。，；：！？":
        if a[-1] == b[0]:
            b = b[1:].lstrip()
            if not b:
                return a
            if _NOSPACE_JOIN_CHAR_RE.match(a[-1]) or _NOSPACE_JOIN_CHAR_RE.match(b[0]):
                return f"{a}{b}"
            return f"{a} {b}"
        return f"{a}{b}"

    # 日语/中文等无空格脚本直接无缝衔接，避免句中插入突兀半角空格
    if _NOSPACE_JOIN_CHAR_RE.match(a[-1]) or _NOSPACE_JOIN_CHAR_RE.match(b[0]):
        return f"{a}{b}"

    return f"{a} {b}"


join_source_texts = join_italian_texts


def join_chinese_texts(
    left: str,
    right: str,
    *,
    left_it: str = "",
    right_it: str = "",
) -> str:
    """智能拼接两段中文字幕，避免两句硬黏在一起或出现双标点。"""
    a = clean_zh_text(left, strip_trailing_punct=False)
    b = clean_zh_text(right, strip_trailing_punct=False)
    if not a:
        return b
    if not b:
        return a

    # 清理右侧开头的冗余标点（如误残留的逗号/句号）
    b_trimmed = b.lstrip("".join(_ZH_LEADING_REDUNDANT_PUNCT)).strip()
    if not b_trimmed:
        return a
    b = b_trimmed

    # 1. 左侧末尾已有标点或右侧以破折号/省略号连接：直接拼接（不叠双标点）
    if a[-1] in _ZH_EXISTING_END_PUNCT:
        return f"{a}{b}"
    if b.startswith(_ZH_LEADING_CONNECTOR_PUNCT):
        return f"{a}{b}"

    # 左侧若以闭合引号结尾且引号内已有句末标点（如 “很好。”）
    if len(a) >= 2 and a[-1] in _TRAILING_QUOTE_CHARS and a[-2] in _ZH_EXISTING_END_PUNCT:
        return f"{a}{b}"

    # 2. 若左侧明显是未完结的词尾/助词/动宾截断（如 "呼出的" + "二氧化碳"、"足有" + "160公里"），直接拼接
    if any(a.endswith(tail) for tail in _ZH_INCOMPLETE_TAILS):
        return f"{a}{b}"
    if a[-1] in {"有", "达", "约", "近", "超"} and b[0].isdigit():
        return f"{a}{b}"

    # 3. 结合源语言前句（及后句开头）标点决定最自然的中文连接标点
    it_kind = _it_ending_kind(left_it)
    if it_kind == "sentence":
        sep = "！" if left_it.strip().rstrip(_TRAILING_QUOTE_CHARS).endswith(("!", "！")) else "。"
        return f"{a}{sep}{b}"
    if it_kind == "colon" or right_it.lstrip().startswith((":", "：")):
        return f"{a}：{b}"
    if it_kind == "ellipsis":
        return f"{a}……{b}"
    if it_kind == "pause":
        return f"{a}，{b}"

    # 4. 源语言无标点（或未提供源语言）时的兜底逻辑
    if left_it.strip():
        if any(b.startswith(starter) for starter in _ZH_CLAUSE_STARTERS):
            return f"{a}，{b}"
        if any(b.startswith(starter) for starter in _ZH_ATTACH_STARTERS):
            return f"{a}{b}"
        # 源语言无标点时，若右侧仅为 1–2 字尾词（如名词中心语 "矿床"），且非独立疑问/应答词，直接连读
        right_core = b.rstrip("".join(_ZH_EXISTING_END_PUNCT) + _TRAILING_QUOTE_CHARS)
        right_it_clean = right_it.lstrip()
        right_starts_sentence = bool(right_it_clean) and right_it_clean[0].isupper()
        if (
            1 <= _count_zh_chars(right_core) <= 2
            and not right_starts_sentence
            and not b.endswith(("？", "?", "！", "!"))
            and right_core not in _ZH_SHORT_STANDALONE_WORDS
        ):
            return f"{a}{b}"
        # 若左侧最后一个分句很短（< 6 字），视为未完结半句直接连读；否则补逗号避免意群硬粘
        tail_clause = _ZH_CLAUSE_SPLIT_RE.split(a)[-1].strip()
        if _count_zh_chars(tail_clause) >= 6:
            return f"{a}，{b}"
        return f"{a}{b}"

    # 纯中文调用场景（未传 left_it）：默认用中文逗号隔开，避免两句硬黏在一起
    return f"{a}，{b}"


def _can_merge_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    cfg: PacingConfig,
    style: AssStyleConfig,
    qa_thresholds: QaThresholds = DEFAULT_QA_THRESHOLDS,
) -> tuple[bool, str, str, str]:
    """检查相邻两条是否满足全部碎片合并条件，返回 (可否合并, 合并后 it, 合并后 zh, 合并后 it_raw)。"""
    # 拒绝乱序或严重重叠的条目合并，避免产生负时长或吞噬时间段
    if right["start"] < left["start"] - 1e-9:
        return False, "", "", ""

    dur_left = left["end"] - left["start"]
    dur_right = right["end"] - right["start"]
    if dur_left >= cfg.merge_short_threshold and dur_right >= cfg.merge_short_threshold:
        return False, "", "", ""

    gap = right["start"] - left["end"]
    if gap < -0.05 - 1e-9 or gap > cfg.merge_max_gap + 1e-9:
        return False, "", "", ""

    if _ends_with_question(left["it"], left["zh"]):
        return False, "", "", ""

    merged_end = max(left["end"], right["end"])
    total_dur = merged_end - left["start"]
    if total_dur <= 0 or total_dur > cfg.merge_max_duration + 1e-9:
        return False, "", "", ""

    merged_it = join_italian_texts(left["it"], right["it"])
    merged_zh = join_chinese_texts(
        left["zh"],
        right["zh"],
        left_it=left["it"],
        right_it=right["it"],
    )
    merged_it_raw = join_italian_texts(left["it_raw"], right["it_raw"])

    if len(merged_it) > cfg.merge_max_it_chars:
        return False, "", "", ""
    if _count_zh_chars(merged_zh) > cfg.merge_max_zh_chars:
        return False, "", "", ""

    if cfg.enforce_two_line_wrap:
        zh_display = clean_zh_text(merged_zh, strip_trailing_punct=True)
        zh_lines = wrap_chinese(zh_display, max_chars=style.zh_max_chars_per_line)
        if len(zh_lines) > 2 or any(
            visual_zh_width(ln) > qa_thresholds.max_zh_line_chars for ln in zh_lines
        ):
            return False, "", "", ""
        it_lines = wrap_italian(merged_it, max_chars=style.it_max_chars_per_line)
        if len(it_lines) > 2 or any(
            visual_source_width(ln) > qa_thresholds.max_it_line_chars for ln in it_lines
        ):
            return False, "", "", ""

    return True, merged_it, merged_zh, merged_it_raw


def _merge_pair_score(left: dict[str, Any], right: dict[str, Any], cfg: PacingConfig) -> float:
    """为合法候选合并边打分：优先把未完结短语与同句归并，避免跨句号硬粘。"""
    score = 0.0
    it_kind = _it_ending_kind(left["it"])

    if it_kind == "none":
        # 前句完全无标点（在词中间截断），极强信号表明与后句同属一句
        score += 14.0
    elif it_kind in {"pause", "colon", "ellipsis"}:
        # 前句以逗号/冒号/分号停顿，强信号表明后句延续当前意群
        score += 10.0
    else:
        # 前句已以句号/感叹号完结，优先级低于同句连接
        score += 0.0

    # 若右侧以句末标点收尾，且左侧未收尾，合并后形成完整句，额外加分
    if it_kind != "sentence" and _it_ending_kind(right["it"]) == "sentence":
        score += 2.0

    # 越短的碎片越优先被吸收
    min_dur = min(left["end"] - left["start"], right["end"] - right["start"])
    score += max(0.0, cfg.merge_short_threshold - min_dur) * 1.5

    # 句间停顿越短，语义连贯度越高
    gap = max(0.0, right["start"] - left["end"])
    score -= gap * 4.0

    # 轻微偏好合并后时长均衡（<= 5.5s 最佳）
    total_dur = right["end"] - left["start"]
    score -= max(0.0, total_dur - 5.5) * 0.5
    return score


def merge_fragment_segments(
    segments: list[dict[str, Any]],
    *,
    cfg: PacingConfig = DEFAULT_PACING_CONFIG,
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
) -> list[dict[str, Any]]:
    """阶段一：按语义亲和度优先合并相邻碎片短句，合并后重编 1..N ID。"""
    if not segments:
        return []

    working: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, start=1):
        start = float(seg["start"])
        end = float(seg["end"])
        _validate_segment_times(start, end, seg.get("id", idx))
        src_ids = seg.get("source_ids")
        if isinstance(src_ids, list) and src_ids:
            source_ids = [int(x) for x in src_ids]
        else:
            source_ids = [int(seg.get("id", idx))]

        it_val = clean_it_text(_safe_text(seg.get("it")))
        it_raw_val = clean_it_text(
            _safe_text(seg.get("it_raw") if seg.get("it_raw") is not None else seg.get("it"))
        )
        zh_val = clean_zh_text(_safe_text(seg.get("zh")), strip_trailing_punct=False)
        working.append(
            {
                "id": int(seg.get("id", idx)),
                "start": round(start, 3),
                "end": round(end, 3),
                "it_raw": it_raw_val,
                "it": it_val,
                "zh": zh_val,
                "source_ids": source_ids,
            }
        )

    if cfg.enable_merge:
        while len(working) >= 2:
            best_idx = -1
            best_score = float("-inf")
            best_texts: tuple[str, str, str] = ("", "", "")

            for i in range(len(working) - 1):
                ok, m_it, m_zh, m_it_raw = _can_merge_pair(
                    working[i], working[i + 1], cfg, style
                )
                if not ok:
                    continue
                score = _merge_pair_score(working[i], working[i + 1], cfg)
                if score > best_score:
                    best_score = score
                    best_idx = i
                    best_texts = (m_it, m_zh, m_it_raw)

            if best_idx < 0:
                break

            left = working[best_idx]
            right = working[best_idx + 1]
            merged_seg = {
                "id": left["id"],
                "start": left["start"],
                "end": max(left["end"], right["end"]),
                "it_raw": best_texts[2],
                "it": best_texts[0],
                "zh": best_texts[1],
                "source_ids": left["source_ids"] + right["source_ids"],
            }
            working[best_idx : best_idx + 2] = [merged_seg]

    for new_id, seg in enumerate(working, start=1):
        seg["id"] = new_id
    return working


def apply_reading_pace(
    segments: list[dict[str, Any]],
    *,
    cfg: PacingConfig = DEFAULT_PACING_CONFIG,
    media_duration: float | None = None,
) -> list[dict[str, Any]]:
    """阶段二：执行提前入画（Lead-in）、消除微短闪黑、句尾缓读延留与强不变量保护。"""
    if media_duration is not None and (not math.isfinite(media_duration) or media_duration <= 0):
        raise ValueError(f"media_duration 必须为有限正数：{media_duration}")
    if not segments:
        return []

    paced: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments, start=1):
        start = float(seg["start"])
        end = float(seg["end"])
        _validate_segment_times(start, end, seg.get("id", idx))
        copied = dict(seg)
        copied["id"] = idx
        copied["start"] = round(start, 3)
        copied["end"] = round(end, 3)
        paced.append(copied)

    n = len(paced)
    orig_ends = [seg["end"] for seg in paced]

    # Step 2.1: 提前入画（Lead-in）
    # 基于原始前条 end（第 0 条基于 0.0）计算前置空白，先固定所有 start，防止与后续延留冲突
    for i in range(n):
        cur_start = paced[i]["start"]
        cur_end = paced[i]["end"]
        cur_dur = cur_end - cur_start
        gap_prev = cur_start if i == 0 else cur_start - orig_ends[i - 1]

        if gap_prev > cfg.lead_in_min_gap + 1e-9:
            lead = min(cfg.lead_in_max, gap_prev - cfg.lead_in_keep_gap)
            if cur_dur < cfg.max_paced_duration:
                lead = min(lead, cfg.max_paced_duration - cur_dur)
            else:
                lead = 0.0
            if lead > 0:
                paced[i]["start"] = round(max(0.0, cur_start - lead), 3)

    # Step 2.2: 消除微短闪黑（Gap Bridging）+ 句尾缓读延留（Trailing Hold）
    for i in range(n):
        cur_start = paced[i]["start"]
        cur_end = paced[i]["end"]
        cur_dur = cur_end - cur_start
        # 允许的最大新增时长（若原本已超上限则不再延长）
        dur_headroom = max(0.0, cfg.max_paced_duration - cur_dur)

        if i < n - 1:
            next_start = paced[i + 1]["start"]
            gap_next = next_start - cur_end

            if cfg.bridge_min_gap - 1e-9 <= gap_next <= cfg.bridge_max_gap + 1e-9:
                # 消除微短闪黑：延伸至 next_start - 0.04s
                ext = max(0.0, (next_start - cfg.bridge_target_gap) - cur_end)
                ext = min(ext, dur_headroom)
                if ext > 0:
                    paced[i]["end"] = round(cur_end + ext, 3)
            elif gap_next > cfg.bridge_max_gap + 1e-9:
                # 常规句尾缓读延留：min(0.80s, gap_next - 0.12s)
                normal_ext = max(0.0, min(cfg.hold_max, gap_next - cfg.hold_keep_gap))
                ext = normal_ext

                # 短句补偿：若常规延留后仍 < 2.2s 且后面留白充足，最多延至凑足 2.2s
                if cur_dur + normal_ext < cfg.short_target_duration - 1e-9:
                    needed = cfg.short_target_duration - cur_dur
                    short_ext = min(
                        needed,
                        cfg.short_hold_max,
                        max(0.0, gap_next - cfg.short_hold_keep_gap),
                    )
                    ext = max(normal_ext, short_ext)

                ext = min(ext, dur_headroom)
                if ext > 0:
                    paced[i]["end"] = round(cur_end + ext, 3)
        else:
            # 最后一条字幕：最多延留 +0.80s（短句可凑足 2.2s 且增幅 <= 1.2s），不超过视频总时长
            ext = cfg.hold_max
            if cur_dur + ext < cfg.short_target_duration - 1e-9:
                needed = cfg.short_target_duration - cur_dur
                ext = max(ext, min(needed, cfg.short_hold_max))
            ext = min(ext, dur_headroom)
            new_end = cur_end + ext
            paced[i]["end"] = round(new_end, 3)

    # 若传入 media_duration，限制延留后的条目不超过视频总时长（且不破坏正时长）
    media_cap_ms: int | None = None
    if media_duration is not None:
        media_cap_ms = round(media_duration * 1000)
        for i, seg in enumerate(paced):
            if orig_ends[i] <= media_duration + 1e-9 and seg["end"] > media_duration:
                clamped = round(media_duration, 3)
                if clamped > seg["start"]:
                    seg["end"] = clamped

    # Step 2.3: 强不变量护栏——确保严格递增、相邻至少留 min_gap（0.03s）、无负时长且 ASS 可见
    enforce_media_cap = (
        media_cap_ms
        if media_cap_ms is not None and max(orig_ends) <= media_duration + 1e-9
        else None
    )
    _enforce_timing_invariants(
        paced,
        min_gap=cfg.min_gap,
        min_duration=cfg.min_duration,
        media_cap_ms=enforce_media_cap,
    )
    return paced


def _enforce_timing_invariants(
    segments: list[dict[str, Any]],
    *,
    min_gap: float = 0.03,
    min_duration: float = 0.25,
    media_cap_ms: int | None = None,
) -> None:
    """原地强制保障时间轴严格递增、无重叠（至少留 min_gap 间隙）、无负时长及 ASS 厘秒可见。"""
    if not segments:
        return

    min_gap_ms = round(min_gap * 1000)
    # 至少保留 20ms，确保 ASS 厘秒（10ms 精度）四舍五入后依然严格 end > start
    min_visible_ms = 20
    min_dur_ms = max(min_visible_ms, round(min_duration * 1000))

    # 转为整数毫秒运算，彻底规避浮点舍入引起的 0.029999s 漂移
    starts = [max(0, round(float(s["start"]) * 1000)) for s in segments]
    ends = [round(float(s["end"]) * 1000) for s in segments]

    for i in range(len(segments)):
        if ends[i] - starts[i] < min_visible_ms:
            ends[i] = starts[i] + min_dur_ms

    for i in range(len(segments) - 1):
        gap_ms = starts[i + 1] - ends[i]
        if gap_ms >= min_gap_ms:
            continue

        # 优先收缩前一条的 end 留出 min_gap
        desired_prev_end = starts[i + 1] - min_gap_ms
        # 确保前一条至少保有安全正时长（若原时长本就小于 min_dur_ms 则保留至少一半且 >= 20ms）
        prev_orig_dur = ends[i] - starts[i]
        prev_floor_dur = min(min_dur_ms, max(min_visible_ms, prev_orig_dur // 2))
        if desired_prev_end - starts[i] >= prev_floor_dur:
            ends[i] = desired_prev_end
        else:
            # 前条过短无法完全回退时，先回退到 floor，再顺推后条 start 并保护后条最小可见时长
            ends[i] = starts[i] + prev_floor_dur
            next_orig_dur = ends[i + 1] - starts[i + 1]
            next_floor_dur = min(min_dur_ms, max(min_visible_ms, next_orig_dur // 2))
            starts[i + 1] = ends[i] + min_gap_ms
            if ends[i + 1] - starts[i + 1] < next_floor_dur:
                ends[i + 1] = starts[i + 1] + next_floor_dur

    # 若启用了视频总时长上限且末尾因顺推越界，在保底可见时长和间隙前提下尽量回拉至上限内
    if media_cap_ms is not None and ends[-1] > media_cap_ms:
        if media_cap_ms - starts[-1] >= min_visible_ms:
            ends[-1] = media_cap_ms
        else:
            # 尝试逐条向前回拉，为末条腾出至少 min_visible_ms 且不低于 0ms
            ends[-1] = max(ends[-1], media_cap_ms)
            if media_cap_ms >= min_visible_ms:
                ends[-1] = media_cap_ms
                starts[-1] = max(0, ends[-1] - min_visible_ms)
                for i in range(len(segments) - 2, -1, -1):
                    max_end = starts[i + 1] - min_gap_ms
                    if ends[i] <= max_end:
                        break
                    ends[i] = max_end
                    if ends[i] - starts[i] < min_visible_ms:
                        starts[i] = max(0, ends[i] - min_visible_ms)
                # 若空间极端不足导致第 0 条也无法满足正时长与间隙，回退为正向重算保证不崩溃
                if any(ends[i] - starts[i] < min_visible_ms for i in range(len(segments))) or any(
                    starts[i] - ends[i - 1] < min_gap_ms for i in range(1, len(segments))
                ):
                    for i in range(len(segments)):
                        if i > 0 and starts[i] < ends[i - 1] + min_gap_ms:
                            starts[i] = ends[i - 1] + min_gap_ms
                        if ends[i] - starts[i] < min_visible_ms:
                            ends[i] = starts[i] + min_visible_ms

    for i, seg in enumerate(segments):
        seg["start"] = round(starts[i] / 1000.0, 3)
        seg["end"] = round(ends[i] / 1000.0, 3)
        if seg["start"] < 0 or seg["end"] <= seg["start"]:
            raise RuntimeError(
                f"时间轴不变量校验失败：条目 #{seg.get('id', i + 1)} "
                f"start={seg['start']}, end={seg['end']}"
            )
        if i > 0 and (starts[i] - ends[i - 1]) < min_gap_ms:
            raise RuntimeError(
                f"时间轴间隙不变量校验失败：条目 #{seg.get('id', i + 1)} 间隙不足 {min_gap}s"
            )


def compute_pacing_stats(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """计算字幕列表的节奏与可读性客观指标（用于前后对比）。"""
    if not segments:
        return {
            "segment_count": 0,
            "median_duration_sec": 0.0,
            "mean_duration_sec": 0.0,
            "min_duration_sec": 0.0,
            "max_duration_sec": 0.0,
            "short_under_2_5s": 0,
            "short_under_2_2s": 0,
            "mean_zh_cps": 0.0,
            "max_zh_cps": 0.0,
            "min_gap_sec": 0.0,
            "gaps_0_15_to_2_0s": 0,
        }

    durations: list[float] = []
    zh_cps_list: list[float] = []
    for seg in segments:
        dur = max(0.001, float(seg["end"]) - float(seg["start"]))
        durations.append(dur)
        zh_clean = clean_zh_text(_safe_text(seg.get("zh")), strip_trailing_punct=True)
        zh_cps_list.append(_count_zh_chars(zh_clean) / dur)

    gaps = [
        round(float(segments[i + 1]["start"]) - float(segments[i]["end"]), 4)
        for i in range(len(segments) - 1)
    ]

    return {
        "segment_count": len(segments),
        "median_duration_sec": round(statistics.median(durations), 3),
        "mean_duration_sec": round(statistics.mean(durations), 3),
        "min_duration_sec": round(min(durations), 3),
        "max_duration_sec": round(max(durations), 3),
        "short_under_2_5s": sum(1 for d in durations if d < 2.5 - 1e-9),
        "short_under_2_2s": sum(1 for d in durations if d < 2.2 - 1e-9),
        "mean_zh_cps": round(statistics.mean(zh_cps_list), 2),
        "max_zh_cps": round(max(zh_cps_list), 2),
        "min_gap_sec": round(min(gaps), 3) if gaps else 0.0,
        "gaps_0_15_to_2_0s": sum(1 for g in gaps if 0.15 - 1e-9 <= g <= 2.0 + 1e-9),
    }


def pace_segments(
    segments: list[dict[str, Any]],
    *,
    cfg: PacingConfig = DEFAULT_PACING_CONFIG,
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
    media_duration: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """端到端执行字幕节奏优化（先合并碎片短句，再做专业缓读延留），返回 (新列表, 前后统计指标)。"""
    before_stats = compute_pacing_stats(segments)
    merged = merge_fragment_segments(segments, cfg=cfg, style=style)
    paced = apply_reading_pace(merged, cfg=cfg, media_duration=media_duration)
    after_stats = compute_pacing_stats(paced)

    merged_pair_count = sum(1 for seg in paced if len(seg.get("source_ids", [])) > 1)
    metrics = {
        "before": before_stats,
        "after": after_stats,
        "segments_reduced": before_stats["segment_count"] - after_stats["segment_count"],
        "merged_groups": merged_pair_count,
    }
    return paced, metrics


def pace_subtitle_file(
    input_json: str | Path,
    output_json: str | Path,
    *,
    cfg: PacingConfig = DEFAULT_PACING_CONFIG,
    style: AssStyleConfig = DEFAULT_ASS_STYLE,
    media_duration: float | None = None,
) -> dict[str, Any]:
    """读取 merged.json，执行节奏优化并保存至独立输出 JSON（禁止覆盖输入文件）。"""
    in_path = Path(input_json).resolve()
    out_path = Path(output_json).resolve()
    if in_path == out_path:
        raise ValueError("禁止覆盖原始字幕 JSON，请指定独立的输出路径（例如 merged_paced.json）")

    data = load_json(in_path)
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise TypeError("输入 JSON 缺少 segments 列表")

    paced_segments, metrics = pace_segments(
        segments,
        cfg=cfg,
        style=style,
        media_duration=media_duration,
    )

    payload: dict[str, Any] = {
        "schema_version": data.get("schema_version", 1),
        "source_raw_asr": data.get("source_raw_asr"),
        "source_merged": str(in_path),
        "source_audio": data.get("source_audio"),
        "language": data.get("language"),
        "offset_seconds": data.get("offset_seconds", 0.0),
        "media_duration": media_duration,
        "pacing_config": asdict(cfg),
        "pacing_metrics": metrics,
        "segment_count": len(paced_segments),
        "segments": paced_segments,
    }
    save_json(out_path, payload)
    return payload
