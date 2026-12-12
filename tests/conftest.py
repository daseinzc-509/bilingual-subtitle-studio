"""Pytest 测试引导：将插件脚本目录加入 sys.path，支持任意工作目录直接执行 pytest。"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "bilingual-subtitle-studio"
    / "scripts"
)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
