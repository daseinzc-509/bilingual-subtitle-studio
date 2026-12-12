"""字幕流水线核心模块单元测试、跨平台多语种配置校验与 FFmpeg 端到端集成测试。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
import wave
from pathlib import Path

import pytest

from subtitle_pipeline.asr import RegroupConfig, regroup_word_segments, run_asr
from subtitle_pipeline.chunks import export_chunks, merge_chunks, save_json
from subtitle_pipeline.cli import build_parser
from subtitle_pipeline.cli import main as cli_main
from subtitle_pipeline.config import (
    DEFAULT_ASS_STYLE,
    get_ffmpeg_bin_dir,
    get_language_config,
)
from subtitle_pipeline.ffmpeg_utils import (
    build_ffmpeg_env,
    burn_mp4,
    extract_audio,
    mux_mkv,
    probe_media,
    render_preview_frames,
    resolve_binary,
)
from subtitle_pipeline.pacing import join_source_texts
from subtitle_pipeline.qa import _contains_source_term, run_qa
from subtitle_pipeline.subtitle_io import (
    clean_zh_text,
    escape_ass_text,
    export_subtitle_bundle,
    format_ass_timestamp,
    format_srt_timestamp,
    render_ass_content,
    render_srt_content,
    visual_source_width,
    wrap_chinese,
    wrap_italian,
    wrap_source_text,
)


def _ffmpeg_or_skip() -> Path:
    try:
        return resolve_binary("ffmpeg")
    except FileNotFoundError:
        pytest.skip("当前环境未安装 FFmpeg 且未设置 FFMPEG_BIN_DIR，跳过 FFmpeg 集成测试")


def _nvenc_available(ffmpeg: Path) -> bool:
    proc = subprocess.run(
        [str(ffmpeg), "-hide_banner", "-encoders"],
        env=build_ffmpeg_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or "h264_nvenc" not in proc.stdout:
        return False
    probe = subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:r=25:d=0.2",
            "-c:v",
            "h264_nvenc",
            "-f",
            "null",
            "-",
        ],
        env=build_ffmpeg_env(),
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


# ---------------------------------------------------------------------------
# 1. 时间戳格式化与文本规整 / 智能折行测试
# ---------------------------------------------------------------------------


def test_timestamp_formatting_and_rollover() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(59.9999) == "00:01:00,000"
    assert format_srt_timestamp(3661.234) == "01:01:01,234"

    assert format_ass_timestamp(0.0) == "0:00:00.00"
    assert format_ass_timestamp(59.999) == "0:01:00.00"
    assert format_ass_timestamp(3661.234) == "1:01:01.23"

    with pytest.raises(ValueError):
        format_srt_timestamp(-0.1)
    with pytest.raises(ValueError):
        format_ass_timestamp(-0.1)


def test_clean_zh_text_punctuation_rules() -> None:
    assert clean_zh_text("格陵兰岛是世界最大的岛屿。") == "格陵兰岛是世界最大的岛屿"
    assert clean_zh_text("这里冰川连绵，") == "这里冰川连绵"
    assert clean_zh_text("我们真的能看到鲸鱼吗？") == "我们真的能看到鲸鱼吗？"
    assert clean_zh_text("太壮观了！") == "太壮观了！"
    assert clean_zh_text("远处的冰山缓缓崩塌……") == "远处的冰山缓缓崩塌……"
    assert clean_zh_text("   ") == ""


def test_smart_wrapping_chinese_and_italian() -> None:
    short_zh = "欢迎来到北极圈"
    assert wrap_chinese(short_zh, max_chars=24) == [short_zh]

    long_zh = "在北极圈西岸的峡湾深处，巨大的冰山正缓缓漂向大海深处"
    zh_lines = wrap_chinese(long_zh, max_chars=20)
    assert len(zh_lines) == 2
    assert zh_lines[0].endswith("，")
    assert not zh_lines[1].startswith(("，", "。", "、"))

    long_src = (
        "We have arrived at the northern bay, facing the icy waters "
        "of the western archipelago."
    )
    src_lines = wrap_italian(long_src, max_chars=52)
    assert len(src_lines) == 2
    assert all(len(ln) <= 52 for ln in src_lines)
    assert " ".join(src_lines) == long_src

    assert wrap_chinese("") == []
    assert wrap_italian("") == []


# ---------------------------------------------------------------------------
# 2. ASS / SRT 导出与跨语种通用配置校验
# ---------------------------------------------------------------------------


def test_ass_and_srt_rendering() -> None:
    segments = [
        {
            "id": 1,
            "start": 60.5,
            "end": 64.25,
            "it": "Welcome to {Iceland}, land of ice and fire.",
            "zh": "欢迎来到{冰岛}，冰与火之地。",
        }
    ]

    ass_bi = render_ass_content(segments, mode="bilingual", style=DEFAULT_ASS_STYLE)
    assert "Title: Bilingual Subtitles" in ass_bi
    assert "PlayResX: 1280" in ass_bi
    assert "PlayResY: 720" in ass_bi
    assert "Style: ZH,Microsoft YaHei,36," in ass_bi
    assert "Style: IT,Microsoft YaHei,21," in ass_bi
    assert "NotoSansSC" not in ass_bi
    assert r"\{冰岛\}" in ass_bi
    assert r"\N{\rIT}" in ass_bi
    assert "欢迎来到\\{冰岛\\}，冰与火之地\\N{\\rIT}Welcome to \\{Iceland\\}" in ass_bi

    ass_zh = render_ass_content(segments, mode="zh", style=DEFAULT_ASS_STYLE)
    assert "Style: IT," not in ass_zh
    assert r"{\rIT}" not in ass_zh

    srt_bi = render_srt_content(segments, mode="bilingual")
    assert "00:01:00,500 --> 00:01:04,250" in srt_bi
    assert "欢迎来到{冰岛}，冰与火之地" in srt_bi
    assert "Welcome to {Iceland}, land of ice and fire." in srt_bi

    srt_src = render_srt_content(segments, mode="source")
    assert "欢迎来到" not in srt_src
    assert "Welcome to {Iceland}" in srt_src
    # 兼容旧 mode="it"
    assert render_srt_content(segments, mode="it") == srt_src


def test_multilingual_config_export_qa_and_glossary(tmp_path: Path) -> None:
    # 1. 多语种元数据解析
    assert get_language_config(None).bilingual_suffix == "双语"
    assert get_language_config(None).iso639_2 == "und"
    assert get_language_config("en").bilingual_suffix == "中英双语"
    assert get_language_config("EN-US").iso639_2 == "eng"
    assert get_language_config("it").bilingual_suffix == "中意双语"
    assert get_language_config("ja").allow_cjk_in_source is True
    assert get_language_config("nl").source_suffix == "nl"

    # 2. 多语种字幕套件导出命名
    segs_en = [{"id": 1, "start": 1.0, "end": 3.0, "it": "Hello world.", "zh": "你好世界"}]
    bundle_generic = export_subtitle_bundle(segs_en, tmp_path / "gen", "ep1")
    assert bundle_generic["bilingual_ass"].name == "ep1_双语.ass"
    assert bundle_generic["source_srt"].name == "ep1_原语.srt"

    bundle_en = export_subtitle_bundle(segs_en, tmp_path / "en", "ep1", source_lang="en")
    assert bundle_en["bilingual_ass"].name == "ep1_中英双语.ass"
    assert bundle_en["source_srt"].name == "ep1_英语.srt"

    # 3. 日语原文包含汉字：传 source_lang="ja" 时 QA 不应误报 CJK_IN_IT
    segs_ja = [{"id": 1, "start": 1.0, "end": 3.5, "it": "東京の冬は静かです。", "zh": "东京的冬天很安静"}]
    qa_ja = run_qa(segs_ja, source_lang="ja")
    assert qa_ja["ok"] is True
    assert qa_ja["error_count"] == 0

    # 4. 通用术语表支持 "source" 键
    glossary_path = tmp_path / "glossary_en.json"
    save_json(
        glossary_path,
        {"terms": [{"source": "glacier", "aliases": ["ice sheet"], "zh": "冰川"}]},
    )
    qa_en = run_qa(
        [{"id": 1, "start": 1.0, "end": 3.5, "it": "The glacier is melting.", "zh": "这座冰川正在融化"}],
        glossary_path=glossary_path,
        source_lang="en",
        strict_glossary=True,
    )
    assert qa_en["ok"] is True
    assert qa_en["metrics"]["glossary_hits"] == 1


def test_ffmpeg_bin_dir_env_and_path_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bin = tmp_path / "custom_ffmpeg" / "bin"
    fake_bin.mkdir(parents=True)
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    fake_exe = fake_bin / exe_name
    fake_exe.write_bytes(b"")
    if os.name != "nt":
        fake_exe.chmod(0o755)

    # 1. 优先响应 FFMPEG_BIN_DIR 环境变量
    monkeypatch.setenv("FFMPEG_BIN_DIR", str(fake_bin))
    assert get_ffmpeg_bin_dir(cwd=tmp_path) == fake_bin
    assert resolve_binary("ffmpeg") == fake_exe.resolve()
    assert str(fake_bin.resolve()).lower() in build_ffmpeg_env()["PATH"].lower()

    # 2. 未设置环境变量时回退工作目录 ./ffmpeg/bin
    monkeypatch.delenv("FFMPEG_BIN_DIR", raising=False)
    local_bin = tmp_path / "ffmpeg" / "bin"
    local_bin.mkdir(parents=True)
    assert get_ffmpeg_bin_dir(cwd=tmp_path) == local_bin

    # 3. 均不存在且 PATH 为空时抛出清晰提示
    empty_cwd = tmp_path / "empty_work"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)
    monkeypatch.setenv("PATH", "")
    assert get_ffmpeg_bin_dir() is None
    with pytest.raises(FileNotFoundError, match="FFMPEG_BIN_DIR"):
        resolve_binary("ffmpeg")


def test_cli_removed_episode_flag_and_requires_video() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["extract-audio", "--episode", "ep1", "--output", "a.wav"])
    assert exc_info.value.code != 0

    with pytest.raises(SystemExit) as exc_info_missing:
        parser.parse_args(["extract-audio", "--output", "a.wav"])
    assert exc_info_missing.value.code != 0


# ---------------------------------------------------------------------------
# 3. 词级时间戳智能重切分测试
# ---------------------------------------------------------------------------


def test_regroup_word_segments_splits_long_speech_and_offsets() -> None:
    # 构造一条 9.5 秒、包含多个词和句中标点的长段，验证是否被拆为 <=5.5s 且无重叠
    words = []
    tokens = [
        "Siamo", "nel", "cuore", "della", "valle.",
        "Davanti", "a", "noi", "si", "estende",
        "un", "enorme", "ghiacciaio,", "antico", "di",
        "migliaia", "di", "anni.", "Il", "silenzio",
        "è", "assoluto.",
    ]
    t = 0.0
    for idx, tok in enumerate(tokens):
        dur = 0.40
        words.append({"word": f" {tok}", "start": t, "end": t + dur})
        t += dur + (0.65 if idx == 4 else 0.05)

    raw_segments = [{"start": 0.0, "end": t, "text": " ".join(tokens), "words": words}]
    regrouped = regroup_word_segments(
        raw_segments,
        offset_seconds=1200.0,
        cfg=RegroupConfig(max_duration=5.5, max_chars=92, pause_gap=0.55),
    )

    assert len(regrouped) >= 3
    prev_end = 0.0
    for idx, seg in enumerate(regrouped, start=1):
        assert seg["id"] == idx
        assert seg["start"] >= 1200.0
        assert seg["end"] > seg["start"]
        assert seg["start"] >= prev_end
        assert (seg["end"] - seg["start"]) <= 5.5 + 0.001
        prev_end = seg["end"]


def test_regroup_word_segments_empty_input() -> None:
    assert regroup_word_segments([]) == []


# ---------------------------------------------------------------------------
# 4. 分块导出与合入校验测试
# ---------------------------------------------------------------------------


def test_chunk_export_and_merge_integrity(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw_asr.json"
    raw_payload = {
        "schema_version": 1,
        "source_audio": "dummy.wav",
        "offset_seconds": 60.0,
        "segments": [
            {
                "id": i,
                "start": 60.0 + i * 2.0,
                "end": 61.8 + i * 2.0,
                "it_raw": f"Sentence {i}.",
                "it": f"Sentence {i}.",
                "zh": "",
            }
            for i in range(1, 6)
        ],
    }
    save_json(raw_path, raw_payload)

    chunks_dir = tmp_path / "chunks"
    manifest = export_chunks(raw_path, chunks_dir, chunk_size=2, context_size=1)
    assert manifest["total_chunks"] == 3

    # 验证第 2 块具备前后上下文窗口
    c2 = json.loads((chunks_dir / "chunk_002.json").read_text(encoding="utf-8"))
    assert len(c2["prev_context"]) == 1
    assert c2["prev_context"][0]["id"] == 2
    assert len(c2["next_context"]) == 1
    assert c2["next_context"][0]["id"] == 5

    # 模拟 Agent 翻译所有分块
    for cp in sorted(chunks_dir.glob("chunk_*.json")):
        data = json.loads(cp.read_text(encoding="utf-8"))
        for item in data["items"]:
            item["zh"] = f"第{item['id']}句译文"
        save_json(cp, data)

    merged_path = tmp_path / "merged.json"
    merged = merge_chunks(raw_path, chunks_dir, merged_path)
    assert merged["segment_count"] == 5
    assert merged["segments"][2]["zh"] == "第3句译文"

    # 若意外篡改时间轴应直接报错拦截
    c1_path = chunks_dir / "chunk_001.json"
    c1 = json.loads(c1_path.read_text(encoding="utf-8"))
    c1["items"][0]["end"] = 999.0
    save_json(c1_path, c1)
    with pytest.raises(ValueError, match="时间轴被意外修改"):
        merge_chunks(raw_path, chunks_dir, merged_path)


# ---------------------------------------------------------------------------
# 5. QA 自动化质量门禁测试
# ---------------------------------------------------------------------------


def test_qa_passes_clean_subtitles_and_checks_glossary(tmp_path: Path) -> None:
    glossary_path = tmp_path / "glossary.json"
    save_json(
        glossary_path,
        {
            "terms": [
                {"it": "Disko Island", "aliases": ["isola di Disko"], "zh": "迪斯科岛"},
                {"it": "Qullissat", "zh": "库利萨特"},
            ]
        },
    )

    clean_segments = [
        {"id": 1, "start": 1200.0, "end": 1203.2, "it": "Eccoci a Disko Island.", "zh": "我们来到了迪斯科岛"},
        {"id": 2, "start": 1203.4, "end": 1206.5, "it": "Questa è l'antica miniera di Qullissat.", "zh": "这里曾是库利萨特的古老煤矿"},
    ]
    report = run_qa(clean_segments, raw_segments=clean_segments, glossary_path=glossary_path)
    assert report["ok"] is True
    assert report["error_count"] == 0
    assert report["metrics"]["glossary_hits"] == 2
    assert report["metrics"]["glossary_mismatches"] == 0

    # 术语译名不一致应被检出
    bad_glossary_segments = [
        {"id": 1, "start": 1200.0, "end": 1203.2, "it": "Eccoci a Disko Island.", "zh": "我们来到了圆盘岛"},
    ]
    warn_report = run_qa(bad_glossary_segments, glossary_path=glossary_path)
    assert warn_report["ok"] is True
    assert warn_report["metrics"]["glossary_mismatches"] == 1

    strict_report = run_qa(
        bad_glossary_segments, glossary_path=glossary_path, strict_glossary=True
    )
    assert strict_report["ok"] is False
    assert any(e["code"] == "GLOSSARY_MISMATCH" for e in strict_report["errors"])


def test_qa_catches_critical_errors() -> None:
    raw = [
        {"id": 1, "start": 1.0, "end": 3.0},
        {"id": 2, "start": 3.5, "end": 5.0},
        {"id": 3, "start": 5.5, "end": 7.0},
    ]
    broken = [
        {"id": 1, "start": 1.0, "end": 3.0, "it": "Hello world", "zh": "Hello world"},  # 漏译
        {"id": 2, "start": 2.5, "end": 2.0, "it": "中文误入", "zh": ""},              # 重叠+倒置+空译+混入中文
    ]
    report = run_qa(broken, raw_segments=raw)
    assert report["ok"] is False
    codes = {e["code"] for e in report["errors"]}
    assert "COUNT_MISMATCH" in codes
    assert "MISSING_IDS" in codes
    assert "UNTRANSLATED_ZH" in codes
    assert "TIMESTAMP_OVERLAP" in codes
    assert "NON_POSITIVE_DURATION" in codes
    assert "CJK_IN_IT" in codes
    assert "EMPTY_ZH" in codes


# ---------------------------------------------------------------------------
# 6. FFmpeg 端到端集成测试（含中文路径 ass= 滤镜安全验证与多语种 MKV 元数据）
# ---------------------------------------------------------------------------


def test_ffmpeg_end_to_end_extract_render_mux_burn(tmp_path: Path) -> None:
    ffmpeg = _ffmpeg_or_skip()
    assert ffmpeg.is_file()

    # 使用含中文目录与中文文件名构造 2 秒 720p25 合成视频（含 AAC 音频）
    cn_dir = tmp_path / "中文测试目录"
    cn_dir.mkdir(parents=True, exist_ok=True)
    src_mkv = cn_dir / "纪录片：测试片段.mkv"

    subprocess.run(
        [
            str(ffmpeg),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=white:s=1280x720:r=25:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(src_mkv),
        ],
        env=build_ffmpeg_env(),
        check=True,
    )

    # 1. 抽取片段音频并验证 16kHz 单声道 WAV
    wav_out = cn_dir / "clip.wav"
    extract_audio(src_mkv, wav_out, start=0.5, duration=1.0)
    with wave.open(str(wav_out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        dur = wf.getnframes() / float(wf.getframerate())
        assert 0.9 <= dur <= 1.1

    # 2. 导出完整 5 件套字幕文件（测试通用多语种 en）
    segments = [
        {
            "id": 1,
            "start": 0.2,
            "end": 1.8,
            "it": "Welcome to the Arctic, land of eternal ice.",
            "zh": "欢迎来到北极，永恒冰雪之地",
        }
    ]
    bundle = export_subtitle_bundle(segments, cn_dir / "subs", "测试视频", source_lang="en")
    assert all(p.is_file() for p in bundle.values())

    # 3. 预览抽帧（中文路径 + ASS 渲染）
    frames = render_preview_frames(
        src_mkv,
        bundle["bilingual_ass"],
        [1.0],
        cn_dir / "frames",
        prefix="gate1",
    )
    assert len(frames) == 1
    assert frames[0].is_file() and frames[0].stat().st_size > 1000

    # 4. 无损 MKV 三轨软封装 + 多语种元数据 + 自动 ffprobe 校验
    out_mkv = cn_dir / "输出_三轨.mkv"
    mux_res = mux_mkv(
        src_mkv,
        out_mkv,
        bilingual_ass=bundle["bilingual_ass"],
        zh_ass=bundle["zh_ass"],
        source_srt=bundle["source_srt"],
        source_lang="en",
        verify=True,
    )
    assert mux_res["verification"]["ok"] is True
    subs_meta = mux_res["verification"]["summary"]["subtitles"]
    assert len(subs_meta) == 3
    assert subs_meta[0]["default"] is True
    assert subs_meta[0]["title"] == "中英双语 (ASS)"
    assert subs_meta[2]["language"] == "eng"
    assert subs_meta[2]["title"] == "English (SRT)"

    # 5. 硬烧录 MP4（默认 libx264 -crf 18 + 有 GPU 时测 h264_nvenc）+ 自动 ffprobe 校验
    out_mp4 = cn_dir / "输出_硬字幕.mp4"
    burn_res = burn_mp4(
        src_mkv,
        bundle["bilingual_ass"],
        out_mp4,
        encoder="libx264",
        crf=18,
        preset="ultrafast",
        verify=True,
    )
    assert burn_res["verification"]["ok"] is True
    probe = probe_media(out_mp4)
    assert probe["format"]["size"]

    if _nvenc_available(ffmpeg):
        out_mp4_nvenc = cn_dir / "输出_硬字幕_nvenc.mp4"
        nvenc_res = burn_mp4(
            src_mkv,
            bundle["bilingual_ass"],
            out_mp4_nvenc,
            encoder="h264_nvenc",
            nvenc_cq=19,
            nvenc_preset="p4",
            verify=True,
        )
        assert nvenc_res["verification"]["ok"] is True

    # 6. 保护原件不被覆盖
    with pytest.raises(ValueError, match="禁止覆盖源视频"):
        mux_mkv(src_mkv, src_mkv, bilingual_ass=bundle["bilingual_ass"])
    with pytest.raises(ValueError, match="禁止覆盖源视频"):
        burn_mp4(src_mkv, bundle["bilingual_ass"], src_mkv)


def test_cli_roundtrip_chunk_merge_qa_export(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.json"
    save_json(
        raw_path,
        {
            "schema_version": 1,
            "source_audio": "sample.wav",
            "offset_seconds": 60.0,
            "segments": [
                {
                    "id": 1,
                    "start": 60.2,
                    "end": 63.4,
                    "it_raw": "Welcome to the glacier.",
                    "it": "Welcome to the glacier.",
                    "zh": "",
                }
            ],
        },
    )
    chunks_dir = tmp_path / "chunks"
    assert cli_main(["chunk", "--raw", str(raw_path), "--chunks-dir", str(chunks_dir)]) == 0

    chunk_file = chunks_dir / "chunk_001.json"
    chunk_data = json.loads(chunk_file.read_text(encoding="utf-8"))
    chunk_data["items"][0]["zh"] = "欢迎来到冰川。"
    save_json(chunk_file, chunk_data)

    merged_path = tmp_path / "merged.json"
    assert (
        cli_main(
            [
                "merge",
                "--raw",
                str(raw_path),
                "--chunks-dir",
                str(chunks_dir),
                "--output",
                str(merged_path),
            ]
        )
        == 0
    )

    report_path = tmp_path / "qa_report.json"
    assert (
        cli_main(
            [
                "qa",
                "--input",
                str(merged_path),
                "--raw",
                str(raw_path),
                "--source-lang",
                "en",
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    assert json.loads(report_path.read_text(encoding="utf-8"))["ok"] is True

    subs_dir = tmp_path / "subs"
    assert (
        cli_main(
            [
                "export-subs",
                "--input",
                str(merged_path),
                "--output-dir",
                str(subs_dir),
                "--basename",
                "sample_ep",
                "--source-lang",
                "en",
            ]
        )
        == 0
    )
    assert (subs_dir / "sample_ep_中英双语.ass").is_file()
    assert (subs_dir / "sample_ep_英语.srt").is_file()


# ---------------------------------------------------------------------------
# 7. 边界回归测试（ASS 反斜杠转义、JSON null、QA 异常输入、乱序词、CFR/B帧 MP4）
# ---------------------------------------------------------------------------


def test_ass_escape_blocks_backslash_control_sequences_and_opening_quote_wrap() -> None:
    escaped = escape_ass_text(r"A\NB\nC\h{tag}")
    # 反斜杠后插入 U+2060 阻断 \N/\n/\h 控制符，同时保留字面花括号转义
    assert r"\N" not in escaped
    assert r"\n" not in escaped
    assert r"\h" not in escaped
    assert r"\{tag\}" in escaped

    # 行尾禁则：开引号不应孤立留在第一行末尾
    s = "在冰川前当地向导微笑着称它为“极地秘密花园”的入口"
    lines = wrap_chinese(s, max_chars=16)
    assert len(lines) == 2
    assert not lines[0].endswith(("“", "「", "《", "（"))


def test_null_fields_and_invalid_timestamp_edits_are_handled_safely(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.json"
    save_json(
        raw_path,
        {
            "segments": [
                {"id": 1, "start": 1.0, "end": 3.0, "it_raw": "Hello.", "it": "Hello.", "zh": ""}
            ]
        },
    )
    chunks_dir = tmp_path / "chunks"
    save_json(
        chunks_dir / "chunk_001.json",
        {"items": [{"id": 1, "start": 1.0, "end": 3.0, "it": None, "zh": None}]},
    )

    merged = merge_chunks(raw_path, chunks_dir, tmp_path / "merged.json")
    assert merged["segments"][0]["it"] == ""
    assert merged["segments"][0]["zh"] == ""

    # QA 对 None 与缺失/非法时间戳应返回结构化错误而非崩溃或变成 "None"
    report = run_qa(
        [
            {"id": 1, "start": 1.0, "end": 3.0, "it": None, "zh": None},
            {"id": 2, "it": "Hello.", "zh": "你好"},
        ]
    )
    codes = {e["code"] for e in report["errors"]}
    assert "EMPTY_IT" in codes
    assert "EMPTY_ZH" in codes
    assert "INVALID_TIMESTAMP" in codes

    # 显式传入不存在的 glossary 路径必须抛出 FileNotFoundError
    with pytest.raises(FileNotFoundError):
        run_qa(
            [{"id": 1, "start": 1.0, "end": 3.0, "it": "Hello.", "zh": "你好"}],
            glossary_path=tmp_path / "missing_glossary.json",
        )

    # allow_timestamp_edit=True 时拒绝倒置或负时间轴
    save_json(
        chunks_dir / "chunk_001.json",
        {"items": [{"id": 1, "start": 5.0, "end": 2.0, "it": "Hello.", "zh": "你好"}]},
    )
    with pytest.raises(ValueError, match="时间轴非法"):
        merge_chunks(
            raw_path, chunks_dir, tmp_path / "merged_bad.json", allow_timestamp_edit=True
        )


def test_qa_matches_export_trailing_punct_and_regroup_handles_unsorted_words() -> None:
    # 24字 + 句末句号在导出时会去除句号，QA 默认应与导出口径一致不误报折行
    zh_24_with_period = "一二三四五六七八九十一二三四五六七八九十一二三四。"
    report = run_qa(
        [{"id": 1, "start": 0.0, "end": 4.0, "it": "Test.", "zh": zh_24_with_period}]
    )
    assert report["ok"] is True
    assert not any(w["code"] == "ZH_TOO_MANY_LINES" for w in report["warnings"])

    # 乱序词级时间戳应被排序清洗，不出现时间段坍缩；负 offset 应被拒绝
    bad_raw = [
        {
            "start": 0.0,
            "end": 5.0,
            "text": "a b c",
            "words": [
                {"word": " a", "start": 3.0, "end": 3.5},
                {"word": " b", "start": 1.0, "end": 1.5},
                {"word": " c", "start": 4.0, "end": 4.5},
            ],
        }
    ]
    regrouped = regroup_word_segments(bad_raw)
    assert len(regrouped) >= 2
    assert regrouped[0]["start"] == 1.0
    assert regrouped[-1]["end"] == 4.5
    for i in range(len(regrouped) - 1):
        assert regrouped[i]["end"] <= regrouped[i + 1]["start"]

    with pytest.raises(ValueError, match="offset_seconds"):
        regroup_word_segments(bad_raw, offset_seconds=-1.0)


def test_burn_mp4_enforces_cfr_and_strips_embedded_subtitles(tmp_path: Path) -> None:
    ffmpeg = _ffmpeg_or_skip()
    # 构造带 B 帧（产生非零 start_time 偏移风险）且内封 SRT 字幕轨的 25fps MKV
    src_video = tmp_path / "bframe_src.mkv"
    srt_path = tmp_path / "embedded.srt"
    srt_path.write_text("1\n00:00:00,200 --> 00:00:01,800\nHello\n", encoding="utf-8")

    subprocess.run(
        [
            str(ffmpeg),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=1280x720:r=25:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=3.0",
            "-i",
            str(srt_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:0",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-c:s",
            "subrip",
            str(src_video),
        ],
        env=build_ffmpeg_env(),
        check=True,
    )

    ass_path = tmp_path / "burn.ass"
    ass_path.write_text(
        render_ass_content(
            [{"id": 1, "start": 0.2, "end": 2.5, "it": "Hello.", "zh": "你好"}],
            mode="bilingual",
        ),
        encoding="utf-8",
    )

    out_mp4 = tmp_path / "burned_cfr.mp4"
    res = burn_mp4(src_video, ass_path, out_mp4, preset="ultrafast", verify=True)
    assert res["verification"]["ok"] is True
    assert res["verification"]["summary"]["video"]["fps"] == pytest.approx(25.0, abs=0.05)
    assert res["verification"]["summary"]["subtitles"] == []


# ---------------------------------------------------------------------------
# 8. 多语种（日语/俄语/韩语）折行拼接、QA 词边界、ASR 参数与元数据透传回归测试
# ---------------------------------------------------------------------------


def test_nospace_japanese_wrapping_joining_and_multilingual_qa(tmp_path: Path) -> None:
    # 1. 日语无空格长句应按视觉宽度均衡折行，避免单行爆屏与日文行首禁则破坏
    ja_long = "東京の冬の朝はとても静かで、遠くに見える雪を頂いた富士山の稜線が朝日を浴びて美しく輝いています。"
    ja_lines = wrap_source_text(ja_long, max_chars=58)
    assert len(ja_lines) == 2
    assert all(visual_source_width(ln) <= 58.0 + 1e-6 for ln in ja_lines)
    assert "".join(ja_lines) == ja_long
    assert not ja_lines[1].startswith(("、", "。", "っ", "ー"))

    # 2. 日语碎片拼接不插入多余半角空格；韩语/俄语保留正常空格
    assert join_source_texts("東京の冬は", "とても静かです。") == "東京の冬はとても静かです。"
    assert join_source_texts("Огромный", "ледник.") == "Огромный ледник."
    assert join_source_texts("차가운", "겨울바람.") == "차가운 겨울바람."

    # 3. 俄语/韩语词边界精确匹配，日语无空格子串正确命中
    assert _contains_source_term("Огромный ледник тает.", "лед") is False
    assert _contains_source_term("Огромный ледник тает.", "ледник") is True
    assert _contains_source_term("차가운 얼음물", "얼음") is False
    assert _contains_source_term("차가운 얼음 바다", "얼음") is True
    assert _contains_source_term("大きな氷河が溶けている。", "氷河") is True

    # 4. 非拉丁语种（俄语/韩语/日语假名/日语原样复制）漏译均被 QA 拦截
    untranslated_segs = [
        {"id": 1, "start": 0.0, "end": 2.0, "it": "Огромный ледник.", "zh": "Огромный ледник."},
        {"id": 2, "start": 2.5, "end": 4.5, "it": "안녕하세요", "zh": "안녕하세요"},
        {"id": 3, "start": 5.0, "end": 7.0, "it": "ありがとう", "zh": "ありがとう"},
        {"id": 4, "start": 7.5, "end": 9.5, "it": "東京の冬は静かです。", "zh": "東京の冬は静かです。"},
    ]
    report = run_qa(untranslated_segs, source_lang="ja")
    assert report["ok"] is False
    untranslated_ids = {
        e["id"] for e in report["errors"] if e["code"] == "UNTRANSLATED_ZH"
    }
    assert untranslated_ids == {1, 2, 3, 4}


def test_asr_kwargs_empty_prompt_and_language_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 生成 0.5 秒 16kHz 单声道静音 WAV
    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 8000)

    captured_calls: list[dict[str, object]] = []

    class _DummyResult:
        def to_dict(self) -> dict[str, object]:
            return {
                "language": "ja",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 0.5,
                        "text": "テスト。",
                        "words": [{"word": "テスト。", "start": 0.0, "end": 0.5}],
                    }
                ],
            }

    class _DummyModel:
        def transcribe(self, audio: str, **kwargs: object) -> _DummyResult:
            captured_calls.append({"audio": audio, **kwargs})
            return _DummyResult()

    dummy_sw = types.ModuleType("stable_whisper")
    dummy_sw.load_faster_whisper = lambda *a, **kw: _DummyModel()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "stable_whisper", dummy_sw)

    # 1. language="auto" + 空 initial_prompt：不传 language 和 initial_prompt，并记录自动检出的 "ja"
    raw_auto = tmp_path / "raw_auto.json"
    run_asr(wav_path, raw_auto, language="auto", initial_prompt="   ")
    assert "language" not in captured_calls[0]
    assert "initial_prompt" not in captured_calls[0]
    saved_auto = json.loads(raw_auto.read_text(encoding="utf-8"))
    assert saved_auto["language"] == "ja"
    assert saved_auto["initial_prompt"] == ""

    # 2. language="en-US" 规范化为 "en"，非空 initial_prompt 正常透传
    raw_en = tmp_path / "raw_en.json"
    run_asr(wav_path, raw_en, language="en-US", initial_prompt="  Glacier  ")
    assert captured_calls[1]["language"] == "en"
    assert captured_calls[1]["initial_prompt"] == "Glacier"
    saved_en = json.loads(raw_en.read_text(encoding="utf-8"))
    assert saved_en["language"] == "en"


def test_language_propagation_cli_font_cwd_glossary_and_ffmpeg_file_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. FFMPEG_BIN_DIR 若指向可执行文件本身，自动解析为其所在目录
    fake_bin = tmp_path / "ff_custom" / "bin"
    fake_bin.mkdir(parents=True)
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    fake_exe = fake_bin / exe_name
    fake_exe.write_bytes(b"")
    if os.name != "nt":
        fake_exe.chmod(0o755)
    monkeypatch.setenv("FFMPEG_BIN_DIR", str(fake_exe))
    assert get_ffmpeg_bin_dir() == fake_bin
    assert resolve_binary("ffmpeg") == fake_exe.resolve()

    # 2. language 元数据从 raw_asr -> merge -> pace -> qa/export-subs 自动透传，并支持 --font
    work_root = tmp_path / "proj"
    (work_root / "work").mkdir(parents=True)
    monkeypatch.chdir(work_root)

    # 动态检测新 cwd 下的 work/glossary.json
    save_json(
        work_root / "work" / "glossary.json",
        {"terms": [{"source": "氷河", "zh": "冰川"}]},
    )

    raw_path = work_root / "raw.json"
    save_json(
        raw_path,
        {
            "schema_version": 1,
            "language": "ja",
            "segments": [
                {
                    "id": 1,
                    "start": 1.0,
                    "end": 3.5,
                    "it_raw": "大きな氷河が見える。",
                    "it": "大きな氷河が見える。",
                    "zh": "",
                }
            ],
        },
    )
    chunks_dir = work_root / "chunks"
    assert cli_main(["chunk", "--raw", str(raw_path), "--chunks-dir", str(chunks_dir)]) == 0
    c1_path = chunks_dir / "chunk_001.json"
    c1 = json.loads(c1_path.read_text(encoding="utf-8"))
    c1["items"][0]["zh"] = "可以看到巨大的冰川"
    save_json(c1_path, c1)

    merged_path = work_root / "merged.json"
    assert (
        cli_main(
            [
                "merge",
                "--raw",
                str(raw_path),
                "--chunks-dir",
                str(chunks_dir),
                "--output",
                str(merged_path),
            ]
        )
        == 0
    )
    assert json.loads(merged_path.read_text(encoding="utf-8"))["language"] == "ja"

    paced_path = work_root / "merged_paced.json"
    assert (
        cli_main(
            [
                "pace",
                "--input",
                str(merged_path),
                "--output",
                str(paced_path),
                "--media-duration",
                "10.0",
            ]
        )
        == 0
    )
    assert json.loads(paced_path.read_text(encoding="utf-8"))["language"] == "ja"

    # 不显式传 --source-lang 与 --glossary：自动读取 language="ja" 与当前目录 work/glossary.json
    qa_report_path = work_root / "qa.json"
    assert (
        cli_main(
            [
                "qa",
                "--input",
                str(paced_path),
                "--strict-glossary",
                "--report",
                str(qa_report_path),
            ]
        )
        == 0
    )
    qa_report = json.loads(qa_report_path.read_text(encoding="utf-8"))
    assert qa_report["ok"] is True
    assert qa_report["metrics"]["glossary_hits"] == 1

    subs_dir = work_root / "subs"
    assert (
        cli_main(
            [
                "export-subs",
                "--input",
                str(paced_path),
                "--output-dir",
                str(subs_dir),
                "--basename",
                "doc_ja",
                "--title",
                "Line1\nLine2",
                "--font",
                "Noto Sans CJK SC",
            ]
        )
        == 0
    )
    ja_ass = subs_dir / "doc_ja_中日双语.ass"
    assert ja_ass.is_file()
    assert (subs_dir / "doc_ja_日语.srt").is_file()
    ass_text = ja_ass.read_text(encoding="utf-8")
    assert "Title: Line1 Line2\n" in ass_text
    assert "Style: ZH,Noto Sans CJK SC,36," in ass_text
    assert "Style: IT,Noto Sans CJK SC,21," in ass_text
