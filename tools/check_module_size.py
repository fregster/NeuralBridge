# SPDX-FileCopyrightText: 2026 Paul Fryer
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fail when a Python module exceeds its line budget from pyproject.toml.

Keeps every file single-focused: a module over budget must be split by
responsibility. Limits live in ``[tool.module-size]``.

Files that were already over budget when the gate was introduced are listed in
``[tool.module-size.baseline]`` with their line count at that time. The baseline is a
ratchet: a listed file may shrink but never grow, and once it is back within its budget
it must be removed from the list. A listed file that no longer exists must be removed too.
"""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_SPLIT_HINT = "Split it by responsibility."


@dataclass(frozen=True, slots=True)
class Budget:
    """Line limits for modules, resolved per path."""

    default: int
    rules: tuple[tuple[str, int], ...]
    exclude: tuple[str, ...]
    baseline: Mapping[str, int] = field(default_factory=dict)

    def limit_for(self, path: PurePosixPath) -> int | None:
        """Return the line limit for ``path``, or None if it is excluded."""
        if any(path.full_match(pattern) for pattern in self.exclude):
            return None
        for pattern, limit in self.rules:
            if path.full_match(pattern):
                return limit
        return self.default


def load_budget(pyproject: Path) -> Budget:
    """Read ``[tool.module-size]`` from ``pyproject``."""
    with pyproject.open("rb") as handle:
        config = cast("dict[str, object]", tomllib.load(handle))
    tool = cast("dict[str, object]", config["tool"])
    section = cast("dict[str, object]", tool["module-size"])
    rules = cast("list[dict[str, object]]", section.get("rules", []))
    return Budget(
        default=cast("int", section["default"]),
        rules=tuple((cast("str", r["glob"]), cast("int", r["max"])) for r in rules),
        exclude=tuple(cast("list[str]", section.get("exclude", []))),
        baseline=dict(cast("dict[str, int]", section.get("baseline", {}))),
    )


def _check_file(path: PurePosixPath, count: int, budget: Budget) -> tuple[str | None, str | None]:
    """Return ``(problem, note)`` for one file; either may be None."""
    limit = budget.limit_for(path)
    baseline = budget.baseline.get(str(path))
    problem: str | None = None
    note: str | None = None
    if limit is None or (baseline is None and count <= limit):
        pass
    elif baseline is None:
        problem = f"{path}: {count} lines > {limit}. {_SPLIT_HINT}"
    elif count <= limit:
        problem = (
            f"{path}: {count} lines is within its budget of {limit}. "
            "Remove it from [tool.module-size.baseline]."
        )
    elif count > baseline:
        problem = (
            f"{path}: {count} lines > baseline {baseline} (budget {limit}). "
            f"Allow-listed files may shrink, never grow. {_SPLIT_HINT}"
        )
    elif count < baseline:
        note = f"{path}: shrank to {count} lines; lower its baseline from {baseline}."
    return problem, note


def evaluate(files: Sequence[Path], budget: Budget) -> tuple[list[str], list[str]]:
    """Return ``(problems, notes)`` for ``files``.

    Problems fail the check; notes are advice (a baseline that can be lowered).
    """
    problems: list[str] = []
    notes: list[str] = []
    for file in files:
        count = len(file.read_text(encoding="utf-8").splitlines())
        problem, note = _check_file(PurePosixPath(file.as_posix()), count, budget)
        if problem:
            problems.append(problem)
        if note:
            notes.append(note)
    return problems, notes


def stale_baseline(budget: Budget, root: Path) -> list[str]:
    """Return one message per baseline entry whose file no longer exists."""
    return [
        f"{name}: listed in [tool.module-size.baseline] but missing. Remove the entry."
        for name in sorted(budget.baseline)
        if not (root / name).is_file()
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Check the given files (pre-commit passes them); return a process exit code."""
    args = sys.argv[1:] if argv is None else list(argv)
    budget = load_budget(Path("pyproject.toml"))
    files = [Path(a) for a in args if a.endswith(".py")]
    problems, notes = evaluate(files, budget)
    problems = stale_baseline(budget, Path()) + problems
    for note in notes:
        print(f"note: {note}", file=sys.stderr)  # noqa: T201 - CLI output
    for problem in problems:
        print(problem, file=sys.stderr)  # noqa: T201 - CLI output
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
