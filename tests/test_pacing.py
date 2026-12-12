"""字幕节奏优化模块（pacing）与 QA --max-duration 单元测试。"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from subtitle_pipeline.chunks import save_json
from subtitle_pipeline.cli import main as cli_main
from subtitle_pipeline.pacing import (
    PacingConfig,
    apply_reading_pace,
    join_chinese_texts,
    join_italian_texts,
    merge_fragment_segments,
    pace_segments,
    pace_subtitle_file,
)
from subtitle_pipeline.qa import run_qa
from subtitle_pipeline.subtitle_io import format_ass_timestamp

# ---------------------------------------------------------------------------
# 1. 双语拼接与标点规则测试
# ---------------------------------------------------------------------------


def test_join_chinese_and_italian_punctuation_rules() -> None:
    # 外语逗号 -> 中文补逗号
    assert (
        join_chinese_texts(
            "欢迎来到北极圈",
            "旅程正式开启",
            left_it="Welcome to the Arctic,",
        )
        == "欢迎来到北极圈，旅程正式开启"
    )
    # 外语句号 -> 中文补句号；感叹号 -> 补感叹号；冒号 -> 补冒号
    assert (
        join_chinese_texts(
            "我的余生都会留在这里",
            "这片冰原宏伟壮丽",
            left_it="Resterò qui per sempre.",
        )
        == "我的余生都会留在这里。这片冰原宏伟壮丽"
    )
    assert (
        join_chinese_texts("太壮观了", "看那座冰山", left_it="Incredibile!")
        == "太壮观了！看那座冰山"
    )
    assert (
        join_chinese_texts(
            "屋里一共有三个房间",
            "一间厨房",
            left_it="Ha tre stanze all'interno:",
        )
        == "屋里一共有三个房间：一间厨房"
    )

    # 已有中文标点不叠加双标点
    assert (
        join_chinese_texts("它们强悍、", "独立自主", left_it="It is strong,")
        == "它们强悍、独立自主"
    )
    assert (
        join_chinese_texts("真的吗？", "是的", left_it="Really?")
        == "真的吗？是的"
    )
    # 右侧误带开头逗号被清理
    assert (
        join_chinese_texts("天气很冷", "，但阳光明媚", left_it="It is cold,")
        == "天气很冷，但阳光明媚"
    )

    # 中文截断虚词结尾不插逗号（即使外语有逗号）
    assert (
        join_chinese_texts(
            "显然，这股从鲸鱼肺部呼出的",
            "二氧化碳气体",
            left_it="Clearly the breath,",
        )
        == "显然，这股从鲸鱼肺部呼出的二氧化碳气体"
    )
    # 外语无标点词中截断直接连读；后句以分句连词开头时补逗号
    assert (
        join_chinese_texts(
            "等冰层",
            "应声裂开",
            left_it="waiting for the ice to",
        )
        == "等冰层应声裂开"
    )
    assert (
        join_chinese_texts(
            "如果海面上有被严密监控的事物",
            "那无疑就是冰山",
            left_it="If anything at sea is closely monitored",
        )
        == "如果海面上有被严密监控的事物，那无疑就是冰山"
    )
    # 数量动宾截断（足有 + 160公里）不插多余逗号
    assert (
        join_chinese_texts(
            "想想看，这座岛全长足有",
            "160公里",
            left_it="This island is long, imagine,",
        )
        == "想想看，这座岛全长足有160公里"
    )
    # 外语右侧冒号开头 -> 中文补冒号；长分句无标点 -> 补逗号避免硬粘；粘着助词开头直接连读
    assert (
        join_chinese_texts(
            "仿佛在靠近某种神圣的存在",
            "屏息静默",
            left_it="as if approaching something sacred",
            right_it=": in silence.",
        )
        == "仿佛在靠近某种神圣的存在：屏息静默"
    )
    assert (
        join_chinese_texts(
            "极地，一片看似毫无历史的白色荒原",
            "寂静无痕",
            left_it="The polar region: a white desert",
        )
        == "极地，一片看似毫无历史的白色荒原，寂静无痕"
    )
    assert (
        join_chinese_texts(
            "三公里半宽的冰墙，两百米高的峭壁",
            "在呼吸、发出吱呀声",
            left_it="a 200-meter ice wall",
        )
        == "三公里半宽的冰墙，两百米高的峭壁在呼吸、发出吱呀声"
    )

    # 外语拼接规范
    assert join_italian_texts("  Ciao  mondo, ", " come   stai? ") == "Ciao mondo, come stai?"
    assert join_italian_texts("Ciao,", ", bene.") == "Ciao, bene."

    # 回归测试：名词短语超短尾词、动补结构“出了”及破折号开头不插多余逗号
    assert (
        join_chinese_texts(
            "不远处则是人类迄今发现的唯一一座天然冰晶石",
            "矿床",
            left_it="Not far away lies the only natural cryolite deposit",
            right_it="ever discovered,",
        )
        == "不远处则是人类迄今发现的唯一一座天然冰晶石矿床"
    )
    assert (
        join_chinese_texts(
            "整整几十万年，最终孕育出了",
            "这座岛",
            left_it="over hundreds of thousands of years, thus creating",
            right_it="this island,",
        )
        == "整整几十万年，最终孕育出了这座岛"
    )
    assert (
        join_chinese_texts(
            "高纬度的气候",
            "——极其严酷",
            left_it="The climate of high latitudes",
            right_it="extremely harsh.",
        )
        == "高纬度的气候——极其严酷"
    )
    # 独立四字评价或独立疑问词仍应保留逗号分隔
    assert (
        join_chinese_texts(
            "一边是6500万年，另一边却是38亿年",
            "相差悬殊",
            left_it="65 million years versus 3.8",
            right_it="billion years:",
        )
        == "一边是6500万年，另一边却是38亿年，相差悬殊"
    )
    assert (
        join_chinese_texts(
            "这座木屋对纪念探险家意义重大",
            "为何？",
            left_it="this cabin is deeply significant to remember the explorer",
            right_it="why?",
        )
        == "这座木屋对纪念探险家意义重大，为何？"
    )


# ---------------------------------------------------------------------------
# 2. 相邻碎片短句合并测试（条件、问句阻断与语义亲和优先）
# ---------------------------------------------------------------------------


def test_merge_fragments_basic_and_id_renumbering() -> None:
    segments = [
        {
            "id": 10,
            "start": 10.0,
            "end": 11.4,
            "it": "Welcome to the glacier,",
            "zh": "欢迎来到冰川",
        },
        {
            "id": 11,
            "start": 11.6,
            "end": 15.2,
            "it": "the journey begins right now.",
            "zh": "旅程现在正式开启",
        },
        {
            "id": 12,
            "start": 16.5,
            "end": 19.5,
            "it": "Ice is everywhere.",
            "zh": "这里四处都是冰雪",
        },
    ]
    snapshot = copy.deepcopy(segments)
    merged = merge_fragment_segments(segments)

    # 不修改原输入
    assert segments == snapshot
    assert len(merged) == 2
    assert [s["id"] for s in merged] == [1, 2]
    assert merged[0]["start"] == 10.0
    assert merged[0]["end"] == 15.2
    assert merged[0]["source_ids"] == [10, 11]
    assert merged[0]["it"] == "Welcome to the glacier, the journey begins right now."
    assert merged[0]["zh"] == "欢迎来到冰川，旅程现在正式开启"


def test_merge_blocks_questions_and_threshold_violations() -> None:
    # 1. 前句外语以问号结尾 -> 禁止合并（防止问答混在一起）
    qa_pair = [
        {"id": 1, "start": 1.0, "end": 2.1, "it": "Where are we going?", "zh": "我们要去哪里？"},
        {"id": 2, "start": 2.2, "end": 3.5, "it": "To the northern bay.", "zh": "去北方海湾"},
    ]
    assert len(merge_fragment_segments(qa_pair)) == 2

    # 带引号包裹的问句同样阻断
    quoted_q = [
        {"id": 1, "start": 1.0, "end": 2.0, "it": 'He asks: "Why?"', "zh": '他问：“为什么？”'},
        {"id": 2, "start": 2.1, "end": 3.2, "it": "Nobody answers.", "zh": "无人作答"},
    ]
    assert len(merge_fragment_segments(quoted_q)) == 2

    # 2. 两条都 >= 2.2s -> 不合并
    both_long = [
        {"id": 1, "start": 1.0, "end": 3.2, "it": "First sentence,", "zh": "第一句"},
        {"id": 2, "start": 3.3, "end": 5.5, "it": "second sentence.", "zh": "第二句"},
    ]
    assert len(merge_fragment_segments(both_long)) == 2

    # 3. 间隙 > 0.45s -> 不合并
    wide_gap = [
        {"id": 1, "start": 1.0, "end": 2.0, "it": "Brief,", "zh": "简短"},
        {"id": 2, "start": 2.50, "end": 4.0, "it": "but distant.", "zh": "但间隔较大"},
    ]
    assert len(merge_fragment_segments(wide_gap)) == 2

    # 4. 合并后总时长 > 7.2s -> 不合并
    too_long_dur = [
        {"id": 1, "start": 1.0, "end": 2.8, "it": "Short,", "zh": "短前句"},
        {"id": 2, "start": 3.0, "end": 8.3, "it": "very long.", "zh": "超长后句"},
    ]
    assert len(merge_fragment_segments(too_long_dur)) == 2

    # 5. 中文字数 > 32 -> 不合并
    too_long_zh = [
        {"id": 1, "start": 1.0, "end": 2.0, "it": "One,", "zh": "一二三四五六七八九十一二三四五六"},
        {"id": 2, "start": 2.1, "end": 4.0, "it": "two.", "zh": "一二三四五六七八九十一二三四五六七"},
    ]
    assert len(merge_fragment_segments(too_long_zh)) == 2

    # 6. 外语字符 > 108 -> 不合并
    too_long_it = [
        {"id": 1, "start": 1.0, "end": 2.0, "it": "a" * 55 + ",", "zh": "前半句"},
        {"id": 2, "start": 2.1, "end": 4.0, "it": "b" * 55 + ".", "zh": "后半句"},
    ]
    assert len(merge_fragment_segments(too_long_it)) == 2

    # 7. 单行无空格超长词超过 QA 单行宽度上限（64）-> 不合并
    wide_line_it = [
        {"id": 1, "start": 1.0, "end": 2.0, "it": "Look", "zh": "快看"},
        {"id": 2, "start": 2.1, "end": 4.0, "it": "x" * 65 + ".", "zh": "超宽词"},
    ]
    assert len(merge_fragment_segments(wide_line_it)) == 2

    # 8. 乱序或严重重叠条目禁止合并（不产生负时长或截短时间范围）
    reversed_segs = [
        {"id": 1, "start": 10.0, "end": 11.5, "it": "One,", "zh": "一"},
        {"id": 2, "start": 5.0, "end": 6.0, "it": "two.", "zh": "二"},
    ]
    merged_rev = merge_fragment_segments(reversed_segs)
    assert len(merged_rev) == 2

    contained_overlap = [
        {"id": 1, "start": 10.0, "end": 12.0, "it": "One,", "zh": "一"},
        {"id": 2, "start": 10.2, "end": 11.0, "it": "two.", "zh": "二"},
    ]
    assert len(merge_fragment_segments(contained_overlap)) == 2

    # 轻微 <= 50ms 重叠允许合并，且合并后 end 取 max(left.end, right.end) 不截短
    slight_overlap = [
        {"id": 1, "start": 10.0, "end": 11.04, "it": "One,", "zh": "一"},
        {"id": 2, "start": 11.0, "end": 11.02, "it": "two.", "zh": "二"},
    ]
    merged_slight = merge_fragment_segments(slight_overlap)
    assert len(merged_slight) == 1
    assert merged_slight[0]["end"] == pytest.approx(11.04, abs=1e-3)


def test_merge_prefers_same_sentence_over_crossing_period() -> None:
    # A 已以句号结束，B("Certo,") 是下一句开头，应优先把 B 与 C 合并而非粘到 A 后面
    segments = [
        {
            "id": 1,
            "start": 10.0,
            "end": 14.0,
            "it": "Indispensabile per vivere nell'Artico.",
            "zh": "这是在北极生存不可或缺的依靠",
        },
        {
            "id": 2,
            "start": 14.2,
            "end": 14.8,
            "it": "Certo,",
            "zh": "当然",
        },
        {
            "id": 3,
            "start": 15.0,
            "end": 18.2,
            "it": "vederli alla catena fa impressione.",
            "zh": "看到它们被拴着难免不是滋味",
        },
    ]
    merged = merge_fragment_segments(segments)
    assert len(merged) == 2
    assert merged[0]["source_ids"] == [1]
    assert merged[1]["source_ids"] == [2, 3]
    assert merged[1]["zh"] == "当然，看到它们被拴着难免不是滋味"


# ---------------------------------------------------------------------------
# 3. 专业缓读延留（Lead-in / Gap Bridging / Trailing Hold）与强不变量测试
# ---------------------------------------------------------------------------


def test_apply_reading_pace_lead_in_bridge_and_trailing_hold() -> None:
    segments = [
        # #1: 前置空白 10.0s > 0.25s -> 提前 0.12s 至 9.88s
        #     原 end=12.0，下条 #2 原 start=12.30 (gap_prev=0.30 > 0.25 -> #2 提前 0.12s 至 12.18)
        #     于是 #1 面对新 gap_next = 12.18 - 12.00 = 0.18s (落在 0.04~0.40s) -> 桥接至 12.14s
        {"id": 1, "start": 10.0, "end": 12.0, "it": "One.", "zh": "第一句"},
        # #2: start=12.18, end=15.00; 下条 #3 原 start=16.50 (gap_prev=1.50 -> #3 提前至 16.38)
        #     #2 面对 gap_next = 16.38 - 15.00 = 1.38s > 0.40s -> 常规延留 +0.80s 至 15.80s
        {"id": 2, "start": 12.3, "end": 15.0, "it": "Two.", "zh": "第二句"},
        # #3: 短句 start=16.38, end=17.40 (时长 1.02s < 2.2s); 下条 #4 原 start=20.00 (-> 19.88)
        #     gap_next = 2.48s 充足 -> 凑足 2.2s 需要 +1.18s (<= 1.2s, 距下条 1.30s >= 0.15s) -> end=18.58
        {"id": 3, "start": 16.5, "end": 17.4, "it": "Three.", "zh": "短句"},
        # #4: 末条字幕，start=19.88, end=22.00，media_duration=22.50 -> 延留被截断到 22.50
        {"id": 4, "start": 20.0, "end": 22.0, "it": "Four.", "zh": "末句"},
    ]
    paced = apply_reading_pace(segments, media_duration=22.50)

    assert paced[0]["start"] == pytest.approx(9.88, abs=1e-3)
    assert paced[0]["end"] == pytest.approx(12.14, abs=1e-3)

    assert paced[1]["start"] == pytest.approx(12.18, abs=1e-3)
    assert paced[1]["end"] == pytest.approx(15.80, abs=1e-3)

    assert paced[2]["start"] == pytest.approx(16.38, abs=1e-3)
    assert paced[2]["end"] == pytest.approx(18.58, abs=1e-3)
    assert paced[2]["end"] - paced[2]["start"] == pytest.approx(2.20, abs=1e-3)

    assert paced[3]["start"] == pytest.approx(19.88, abs=1e-3)
    assert paced[3]["end"] == pytest.approx(22.50, abs=1e-3)


def test_short_hold_respects_max_boost_and_keep_gap() -> None:
    # 短句仅 0.7s，后面留白充足：凑足 2.2s 需 +1.5s，但受最大增幅 1.2s 限制 -> 仅延 +1.2s
    segs_cap = [
        {"id": 1, "start": 1.0, "end": 1.7, "it": "Yes.", "zh": "是的"},
        {"id": 2, "start": 10.0, "end": 13.0, "it": "Later.", "zh": "之后"},
    ]
    paced_cap = apply_reading_pace(segs_cap)
    # start 提前 0.12 -> 0.88 (时长变为 0.82s)，凑 2.2s 需 +1.38s，受 1.2s 增幅上限 -> end = 1.7 + 1.2 = 2.90
    assert paced_cap[0]["start"] == pytest.approx(0.88, abs=1e-3)
    assert paced_cap[0]["end"] == pytest.approx(2.90, abs=1e-3)

    # 短句后方留白刚好 1.0s：lead-in 后 next_start=2.88, gap_next=1.08s
    # 短句延留最多 gap_next - 0.15 = 0.93s，距下条至少留 0.15s
    segs_tight = [
        {"id": 1, "start": 1.0, "end": 1.8, "it": "Yes.", "zh": "是的"},
        {"id": 2, "start": 3.0, "end": 5.5, "it": "Forward.", "zh": "继续"},
    ]
    paced_tight = apply_reading_pace(segs_tight)
    assert paced_tight[1]["start"] == pytest.approx(2.88, abs=1e-3)
    assert paced_tight[1]["start"] - paced_tight[0]["end"] == pytest.approx(0.15, abs=1e-3)


def test_invariants_zero_gap_overlap_and_edge_cases(tmp_path: Path) -> None:
    # 空输入
    empty_out, empty_metrics = pace_segments([])
    assert empty_out == []
    assert empty_metrics["before"]["segment_count"] == 0

    # 多条相邻 gap == 0.0 与轻微重叠，且禁止合并以直测时间轴护栏
    tight = [
        {"id": 1, "start": 0.10, "end": 2.50, "it": "One.", "zh": "一"},
        {"id": 2, "start": 2.50, "end": 5.00, "it": "Two.", "zh": "二"},
        {"id": 3, "start": 4.98, "end": 7.50, "it": "Three.", "zh": "三"},
        {"id": 4, "start": 7.50, "end": 7.70, "it": "Four.", "zh": "四"},
        {"id": 5, "start": 7.70, "end": 10.00, "it": "Five.", "zh": "五"},
    ]
    paced, _ = pace_segments(tight, cfg=PacingConfig(enable_merge=False))
    for i, seg in enumerate(paced):
        assert seg["start"] >= 0.0
        assert seg["end"] > seg["start"]
        if i > 0:
            assert seg["start"] - paced[i - 1]["end"] >= 0.03 - 1e-6

    # 非法 media_duration 与非法时间轴报错
    with pytest.raises(ValueError, match="media_duration"):
        apply_reading_pace(tight, media_duration=0.0)
    with pytest.raises(ValueError, match="时间轴非法"):
        pace_segments([{"id": 1, "start": 5.0, "end": 4.0, "it": "A.", "zh": "甲"}])

    # 禁止覆盖原输入 JSON
    in_file = tmp_path / "merged.json"
    save_json(in_file, {"segments": tight})
    with pytest.raises(ValueError, match="禁止覆盖"):
        pace_subtitle_file(in_file, in_file)


def test_invariants_ass_visibility_media_cap_and_nan_guards() -> None:
    # 1. 多条紧凑重叠 near t=0：每条保护最小可见时长（>=20ms），在 ASS 厘秒级严格不归零、不重叠
    tight4 = [
        {"id": 1, "start": 0.0, "end": 0.2, "it": "A.", "zh": "甲"},
        {"id": 2, "start": 0.1, "end": 0.3, "it": "B.", "zh": "乙"},
        {"id": 3, "start": 0.15, "end": 0.248, "it": "C.", "zh": "丙"},
        {"id": 4, "start": 0.28, "end": 2.0, "it": "D.", "zh": "丁"},
    ]
    out4 = apply_reading_pace(tight4)
    for i, seg in enumerate(out4):
        assert seg["end"] - seg["start"] >= 0.02 - 1e-6
        ass_s = format_ass_timestamp(seg["start"])
        ass_e = format_ass_timestamp(seg["end"])
        assert ass_e > ass_s
        if i > 0:
            assert seg["start"] - out4[i - 1]["end"] >= 0.03 - 1e-6

    # 2. 紧贴 media_duration 的重叠条目经护栏调整后仍不越界且满足不变量
    near_end = [
        {"id": 1, "start": 9.70, "end": 9.90, "it": "A.", "zh": "甲"},
        {"id": 2, "start": 9.85, "end": 10.00, "it": "B.", "zh": "乙"},
        {"id": 3, "start": 9.92, "end": 10.00, "it": "C.", "zh": "丙"},
    ]
    out_cap = apply_reading_pace(near_end, media_duration=10.0)
    assert out_cap[-1]["end"] <= 10.0 + 1e-6
    for i, seg in enumerate(out_cap):
        assert seg["end"] - seg["start"] >= 0.02 - 1e-6
        if i > 0:
            assert seg["start"] - out_cap[i - 1]["end"] >= 0.03 - 1e-6

    # 3. NaN / inf 与非法配置校验拦截
    with pytest.raises(ValueError, match="media_duration"):
        apply_reading_pace(tight4, media_duration=float("nan"))
    with pytest.raises(ValueError, match="media_duration"):
        apply_reading_pace(tight4, media_duration=float("inf"))
    with pytest.raises(ValueError, match="时间轴非法"):
        pace_segments([{"id": 1, "start": float("nan"), "end": 2.0, "it": "A.", "zh": "甲"}])
    with pytest.raises(ValueError, match="PacingConfig"):
        PacingConfig(min_gap=-0.1)
    with pytest.raises(ValueError, match="PacingConfig"):
        PacingConfig(max_paced_duration=0.0)
    with pytest.raises(ValueError, match="bridge_min_gap"):
        PacingConfig(bridge_min_gap=0.5, bridge_max_gap=0.3)
    with pytest.raises(ValueError, match="max_duration"):
        run_qa([{"id": 1, "start": 1.0, "end": 2.0, "it": "A.", "zh": "甲"}], max_duration=float("nan"))


# ---------------------------------------------------------------------------
# 4. QA --max-duration 与 CLI pace 端到端测试
# ---------------------------------------------------------------------------


def test_qa_max_duration_and_cli_pace_roundtrip(tmp_path: Path) -> None:
    in_path = tmp_path / "merged.json"
    payload = {
        "schema_version": 1,
        "segments": [
            {
                "id": 1,
                "start": 10.0,
                "end": 11.4,
                "it": "Welcome to the glacier,",
                "zh": "欢迎来到冰川",
            },
            {
                "id": 2,
                "start": 11.5,
                "end": 17.0,
                "it": "our journey across the ice begins now.",
                "zh": "穿越冰川的旅程现在正式开启",
            },
        ],
    }
    save_json(in_path, payload)
    raw_bytes_before = in_path.read_bytes()

    paced_path = tmp_path / "merged_paced.json"
    rc = cli_main(
        [
            "pace",
            "--input",
            str(in_path),
            "--output",
            str(paced_path),
            "--media-duration",
            "20.0",
        ]
    )
    assert rc == 0
    assert paced_path.is_file()
    # 确认原 merged.json 字节完全未动
    assert in_path.read_bytes() == raw_bytes_before

    paced_data = json.loads(paced_path.read_text(encoding="utf-8"))
    assert paced_data["segment_count"] == 1
    seg = paced_data["segments"][0]
    dur = seg["end"] - seg["start"]
    assert 7.0 <= dur <= 7.5 + 1e-6

    # 默认 QA（6.5s 上限）应产生 LONG_DURATION warning；传 --max-duration 7.5 应 0 warning
    default_qa = run_qa(paced_data["segments"])
    assert default_qa["ok"] is True
    assert any(w["code"] == "LONG_DURATION" for w in default_qa["warnings"])

    relaxed_qa = run_qa(paced_data["segments"], max_duration=7.5)
    assert relaxed_qa["ok"] is True
    assert relaxed_qa["warning_count"] == 0

    report_path = tmp_path / "qa_paced.json"
    rc_qa = cli_main(
        [
            "qa",
            "--input",
            str(paced_path),
            "--max-duration",
            "7.5",
            "--report",
            str(report_path),
        ]
    )
    assert rc_qa == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["warning_count"] == 0
