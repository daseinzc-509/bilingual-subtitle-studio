"""流水线全局配置、跨平台 FFmpeg 探测、多语种元数据、字幕样式与 QA 阈值定义。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# 跨目录通用默认路径（基于当前工作目录）
PROJECT_ROOT = Path.cwd()
WORK_DIR = PROJECT_ROOT / "work"
OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_GLOSSARY_PATH = WORK_DIR / "glossary.json"

# 通用默认引导词为空（具体项目可通过 --initial-prompt 注入领域专名，防止跨语种污染）
DEFAULT_INITIAL_PROMPT = ""


def get_ffmpeg_bin_dir(cwd: Path | None = None) -> Path | None:
    """动态解析 FFmpeg 可执行文件目录。

    优先级：
    1. 环境变量 FFMPEG_BIN_DIR（支持跨平台显式指定）；
    2. 当前工作目录下的 ffmpeg/bin（便携包目录）；
    3. 返回 None，交由系统 PATH（shutil.which）自动探测。
    """
    env_ff = os.environ.get("FFMPEG_BIN_DIR", "").strip()
    if env_ff:
        env_path = Path(env_ff)
        return env_path.parent if env_path.is_file() else env_path

    base = Path(cwd) if cwd is not None else Path.cwd()
    local_bin = base / "ffmpeg" / "bin"
    if local_bin.is_dir():
        return local_bin
    return None


# 启动时的探测快照（运行时工具函数会实时调用 get_ffmpeg_bin_dir() 以响应环境变量变化）
FFMPEG_BIN_DIR: Path | None = get_ffmpeg_bin_dir()


@dataclass(frozen=True)
class SourceLanguageConfig:
    """源语言（外语）多语种标签与元数据配置。"""

    code: str
    iso639_2: str
    native_name: str
    zh_name: str
    bilingual_suffix: str
    source_suffix: str
    allow_cjk_in_source: bool = False


LANGUAGE_PRESETS: dict[str, SourceLanguageConfig] = {
    "en": SourceLanguageConfig(
        code="en",
        iso639_2="eng",
        native_name="English",
        zh_name="英语",
        bilingual_suffix="中英双语",
        source_suffix="英语",
    ),
    "it": SourceLanguageConfig(
        code="it",
        iso639_2="ita",
        native_name="Italiano",
        zh_name="意大利语",
        bilingual_suffix="中意双语",
        source_suffix="意大利语",
    ),
    "fr": SourceLanguageConfig(
        code="fr",
        iso639_2="fre",
        native_name="Français",
        zh_name="法语",
        bilingual_suffix="中法双语",
        source_suffix="法语",
    ),
    "de": SourceLanguageConfig(
        code="de",
        iso639_2="ger",
        native_name="Deutsch",
        zh_name="德语",
        bilingual_suffix="中德双语",
        source_suffix="德语",
    ),
    "es": SourceLanguageConfig(
        code="es",
        iso639_2="spa",
        native_name="Español",
        zh_name="西班牙语",
        bilingual_suffix="中西双语",
        source_suffix="西班牙语",
    ),
    "ja": SourceLanguageConfig(
        code="ja",
        iso639_2="jpn",
        native_name="日本語",
        zh_name="日语",
        bilingual_suffix="中日双语",
        source_suffix="日语",
        allow_cjk_in_source=True,
    ),
    "ko": SourceLanguageConfig(
        code="ko",
        iso639_2="kor",
        native_name="한국어",
        zh_name="韩语",
        bilingual_suffix="中韩双语",
        source_suffix="韩语",
    ),
    "ru": SourceLanguageConfig(
        code="ru",
        iso639_2="rus",
        native_name="Русский",
        zh_name="俄语",
        bilingual_suffix="中俄双语",
        source_suffix="俄语",
    ),
    "pt": SourceLanguageConfig(
        code="pt",
        iso639_2="por",
        native_name="Português",
        zh_name="葡萄牙语",
        bilingual_suffix="中葡双语",
        source_suffix="葡萄牙语",
    ),
}

GENERIC_LANGUAGE_CONFIG = SourceLanguageConfig(
    code="und",
    iso639_2="und",
    native_name="Original",
    zh_name="原语",
    bilingual_suffix="双语",
    source_suffix="原语",
)


def get_language_config(lang_code: str | None = None) -> SourceLanguageConfig:
    """根据 ISO-639-1 语言代码获取多语种导出/封装配置，未指定时返回通用双语配置。"""
    if not lang_code or not lang_code.strip():
        return GENERIC_LANGUAGE_CONFIG

    norm = lang_code.strip().lower().replace("_", "-")
    primary = norm.split("-", 1)[0]
    if primary in LANGUAGE_PRESETS:
        return LANGUAGE_PRESETS[primary]

    iso3 = primary if len(primary) == 3 and primary.isalpha() else "und"
    label = norm.upper()
    return SourceLanguageConfig(
        code=norm,
        iso639_2=iso3,
        native_name=label,
        zh_name=label,
        bilingual_suffix="双语",
        source_suffix=norm,
    )


@dataclass(frozen=True)
class AssStyleConfig:
    """720p 抗高亮度背景双语 ASS 排版样式配置。

    注意：Windows 下 libass 加载可变字体（如 NotoSansSC-VF.ttf）易回退为极细字重，
    因此默认使用静态粗体 Microsoft YaHei（Bold=-1）。
    ASS 颜色格式为 &HAABBGGRR（Alpha-Blue-Green-Red）。
    """

    play_res_x: int = 1280
    play_res_y: int = 720
    font_name: str = "Microsoft YaHei"

    # 上排主中文字幕样式
    zh_font_size: int = 36
    zh_bold: int = -1
    zh_primary_colour: str = "&H00FFFFFF"  # 纯白
    zh_outline_colour: str = "&H00000000"  # 纯黑描边
    zh_back_colour: str = "&H96000000"     # 半透明黑色投影
    zh_outline: float = 2.8
    zh_shadow: float = 1.6

    # 下排副外语（原语）字幕样式（柔和暖黄以区分层级，在高亮背景上依旧高对比度）
    it_font_size: int = 21
    it_bold: int = -1
    it_primary_colour: str = "&H009CEEFF"  # 柔和浅黄 RGB(255, 238, 156)
    it_outline_colour: str = "&H00000000"
    it_back_colour: str = "&H96000000"
    it_outline: float = 2.1
    it_shadow: float = 1.2

    # 边距与对齐（Alignment=2 为底部居中）
    alignment: int = 2
    margin_l: int = 48
    margin_r: int = 48
    margin_v: int = 26

    # 双语智能换行宽度阈值
    zh_max_chars_per_line: int = 24
    it_max_chars_per_line: int = 58


@dataclass(frozen=True)
class QaThresholds:
    """自动化字幕质量门禁阈值配置。"""

    max_zh_cps: float = 9.0            # 中文字速上限（字/秒）
    max_zh_line_chars: int = 26        # 中文单行最大字数
    max_it_line_chars: int = 64        # 外语单行最大字符数
    max_segment_duration: float = 6.5  # 单条时长告警上限（秒）
    min_segment_duration: float = 0.25
    time_tolerance: float = 0.005      # 时间轴浮点容差（秒）


DEFAULT_ASS_STYLE = AssStyleConfig()
DEFAULT_QA_THRESHOLDS = QaThresholds()
