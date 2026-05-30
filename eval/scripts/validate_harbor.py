#!/usr/bin/env python3
"""Validate the Harbor Python benchmark directory structure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "harbor" / "python"
DEFAULT_ALLOWED_MISSING = {"python-003", "python-076", "python-090"}
REQUIRED_PATHS = (
    "instruction.md",
    "task.toml",
    "environment/Dockerfile",
    "environment/workspace",
    "tests/test_main.py",
)


def normalize_task_name(value: str) -> str:
    value = value.strip()
    if value.startswith("python-"):
        value = value.removeprefix("python-")
    if not value.isdigit():
        raise ValueError(f"Invalid task number: {value!r}")
    return f"python-{int(value):03d}"


def parse_task_list(value: str) -> set[str]:
    if not value:
        return set()
    return {
        normalize_task_name(part)
        for part in value.split(",")
        if part.strip()
    }


def build_expected_tasks(start: int, end: int, allowed_missing: set[str]) -> list[str]:
    return [
        f"python-{number:03d}"
        for number in range(start, end + 1)
        if f"python-{number:03d}" not in allowed_missing
    ]


def validate(source_root: Path, start: int, end: int, allowed_missing: set[str]) -> dict:
    existing = {
        path.name
        for path in source_root.glob("python-[0-9][0-9][0-9]")
        if path.is_dir()
    }
    expected = set(build_expected_tasks(start, end, allowed_missing))

    missing_tasks = sorted(expected - existing)
    unexpected_tasks = sorted(
        task for task in existing - expected if task not in allowed_missing
    )
    required_missing: dict[str, list[str]] = {}

    for task in sorted(existing & expected):
        task_dir = source_root / task
        missing_paths = [
            rel_path
            for rel_path in REQUIRED_PATHS
            if not (task_dir / rel_path).exists()
        ]
        if missing_paths:
            required_missing[task] = missing_paths

    ok = not missing_tasks and not unexpected_tasks and not required_missing
    return {
        "ok": ok,
        "source_root": str(source_root),
        "expected_count": len(expected),
        "existing_expected_count": len(existing & expected),
        "allowed_missing": sorted(allowed_missing),
        "missing_tasks": missing_tasks,
        "unexpected_tasks": unexpected_tasks,
        "required_missing": required_missing,
    }


def get_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate harbor/python task folders and required files."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="harbor/python directory to validate.",
    )
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=200)
    parser.add_argument(
        "--allow-missing",
        type=str,
        default="003,076,090",
        help="Comma-separated task numbers intentionally absent from the dataset.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of a short text report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = get_cli().parse_args(argv)
    source_root = args.source_root.resolve()
    if not source_root.is_dir():
        print(f"ERROR: source root does not exist: {source_root}", file=sys.stderr)
        return 2

    try:
        allowed_missing = parse_task_list(args.allow_missing)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    report = validate(source_root, args.start, args.end, allowed_missing)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"status={status}")
        print(f"source_root={report['source_root']}")
        print(f"expected_count={report['expected_count']}")
        print(f"existing_expected_count={report['existing_expected_count']}")
        print(f"allowed_missing={','.join(report['allowed_missing'])}")
        if report["missing_tasks"]:
            print(f"missing_tasks={','.join(report['missing_tasks'])}")
        if report["unexpected_tasks"]:
            print(f"unexpected_tasks={','.join(report['unexpected_tasks'])}")
        if report["required_missing"]:
            print("required_missing:")
            for task, paths in report["required_missing"].items():
                print(f"  {task}: {', '.join(paths)}")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
