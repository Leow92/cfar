"""Tests for the bundled agent skill — the template must stay importable."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[1] / "skills" / "cfar-gating"

pytestmark = pytest.mark.skipif(
    not SKILL_DIR.exists(),
    reason="skills/ is a repo artifact, not part of the installed wheel",
)


def test_template_compiles() -> None:
    py_compile.compile(str(SKILL_DIR / "template.py"), doraise=True)


def test_skill_mentions_the_core_verbs() -> None:
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    for verb in (
        "calibrate_from_texts",
        "validate_from_texts",
        "validate_system_from_texts",
        "plan_pfa",
        "decide",
        "compare_scorers",
    ):
        assert verb in text, f"skill workflow lost {verb}"
