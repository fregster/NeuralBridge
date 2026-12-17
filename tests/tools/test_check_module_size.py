# SPDX-FileCopyrightText: 2026 Paul Fryer
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for tools/check_module_size.py (the module-size ratchet gate)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).parents[2]


def _load_tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "check_module_size", ROOT / "tools" / "check_module_size.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


cms = _load_tool()

BUDGET = cms.Budget(
    default=3,
    rules=(("tests/**", 5),),
    exclude=("probe/**",),
    baseline={"src/legacy.py": 6},
)


def _write(root: Path, name: str, lines: int) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x\n" * lines, encoding="utf-8")
    return Path(name)


@pytest.mark.parametrize(
    ("path", "expected"),
    [("src/x.py", 3), ("tests/a/b.py", 5), ("probe/p.py", None)],
)
def test_limit_for(path: str, expected: int | None) -> None:
    """Rules match by glob, excluded paths have no limit, the rest get the default."""
    assert BUDGET.limit_for(PurePosixPath(path)) == expected


def test_evaluate_reports_only_files_over_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file within budget passes; one over budget fails; excluded files are ignored."""
    monkeypatch.chdir(tmp_path)
    files = [
        _write(tmp_path, "src/ok.py", 3),
        _write(tmp_path, "src/big.py", 4),
        _write(tmp_path, "probe/huge.py", 99),
    ]
    problems, notes = cms.evaluate(files, BUDGET)
    assert problems == ["src/big.py: 4 lines > 3. Split it by responsibility."]
    assert notes == []


@pytest.mark.parametrize(
    ("lines", "problem", "note"),
    [
        (6, None, None),
        (7, "> baseline 6 (budget 3)", None),
        (5, None, "shrank to 5 lines; lower its baseline from 6."),
        (3, "within its budget of 3. Remove it", None),
    ],
)
def test_baseline_is_a_ratchet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lines: int,
    problem: str | None,
    note: str | None,
) -> None:
    """Allow-listed files may stay or shrink, never grow, and leave the list once in budget."""
    monkeypatch.chdir(tmp_path)
    problems, notes = cms.evaluate([_write(tmp_path, "src/legacy.py", lines)], BUDGET)
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1
        assert problem in problems[0]
    if note is None:
        assert notes == []
    else:
        assert notes == [f"src/legacy.py: {note}"]


def test_stale_baseline_entry_is_reported(tmp_path: Path) -> None:
    """A baseline entry for a file that no longer exists must be removed."""
    assert cms.stale_baseline(BUDGET, tmp_path) == [
        "src/legacy.py: listed in [tool.module-size.baseline] but missing. Remove the entry."
    ]
    _write(tmp_path, "src/legacy.py", 6)
    assert cms.stale_baseline(BUDGET, tmp_path) == []


def test_main_prints_problems_and_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() reads pyproject.toml from the working directory and ignores non-Python files."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(
        '[tool.module-size]\ndefault = 2\n[tool.module-size.baseline]\n"old.py" = 5\n',
        encoding="utf-8",
    )
    _write(tmp_path, "old.py", 4)
    _write(tmp_path, "new.py", 3)
    assert cms.main(["old.py", "new.py", "README.md"]) == 1
    err = capsys.readouterr().err
    assert "note: old.py: shrank to 4 lines" in err
    assert "new.py: 3 lines > 2." in err
    assert cms.main(["old.py"]) == 0


def test_repo_config_loads_and_every_tracked_file_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real configuration parses, and this repository passes its own gate."""
    monkeypatch.chdir(ROOT)
    budget = cms.load_budget(ROOT / "pyproject.toml")
    assert budget.default == 300
    assert budget.limit_for(PurePosixPath("tools/x.py")) == 200
    assert budget.limit_for(PurePosixPath("tests/unit/x.py")) == 500
    files = [p.relative_to(ROOT) for p in (ROOT / "tools").glob("*.py")]
    files.append(Path(__file__).relative_to(ROOT))
    assert cms.main([str(f) for f in files]) == 0
