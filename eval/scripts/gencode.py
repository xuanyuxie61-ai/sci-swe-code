#!/usr/bin/env python3
"""Generate repaired Harbor Python task workspaces with Claude Code.

Each Harbor task is a standalone python-XXX directory with one instruction.md.
The task is copied to eval_results first, then Claude edits the copied
environment/workspace so the source dataset stays unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = REPO_ROOT / "harbor" / "python"
DEFAULT_OUTPUT_BASE = REPO_ROOT / "eval_results" / "harbor_python" / "claude_runs"
INSTRUCTION_MARKER = "## 要求"
IGNORED_COPY_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "solution",
}
DEFAULT_ALLOWED_TOOLS = [
    "Read",
    "Edit",
    "MultiEdit",
    "Write",
    "Glob",
    "Grep",
    "LS",
    "Bash(*)",
    "PowerShell(*)",
]
DEFAULT_DISALLOWED_TOOLS = [
    "Bash(cd*)",
    "Bash(* cd*)",
    "Bash(pushd*)",
    "Bash(* pushd*)",
    "Bash(*pip*)",
    "PowerShell(Set-Location*)",
    "PowerShell(* Set-Location*)",
    "PowerShell(cd*)",
    "PowerShell(* cd*)",
    "PowerShell(*pip*)",
]


def normalize_task_name(value: str) -> str:
    value = value.strip()
    if value.startswith("python-"):
        value = value.removeprefix("python-")
    if not value.isdigit():
        raise ValueError(f"Invalid task name/number: {value!r}")
    return f"python-{int(value):03d}"


def parse_task_list(value: str | None) -> set[str]:
    if not value:
        return set()
    return {
        normalize_task_name(part)
        for part in value.split(",")
        if part.strip()
    }


def model_dir_name(model: str | None) -> str:
    raw = (model or "claude-default").strip() or "claude-default"
    raw = Path(raw).parts[-1]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)
    return safe.strip("._-") or "claude-default"


def parse_tool_list(value: str | None, default: list[str]) -> list[str]:
    if value is None:
        return default
    if not value.strip():
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def discover_tasks(
    source_root: Path,
    start: int,
    end: int,
    only: set[str],
    skip: set[str],
) -> list[Path]:
    tasks = sorted(
        p for p in source_root.glob("python-[0-9][0-9][0-9]")
        if p.is_dir()
    )
    selected: list[Path] = []
    for task_dir in tasks:
        task_name = task_dir.name
        task_num = int(task_name.removeprefix("python-"))
        if only:
            if task_name not in only:
                continue
        elif not (start <= task_num <= end):
            continue
        if task_name in skip:
            continue
        selected.append(task_dir)
    return selected


def read_prompt(instruction_path: Path) -> str:
    text = instruction_path.read_text(encoding="utf-8")
    if INSTRUCTION_MARKER in text:
        return text.split(INSTRUCTION_MARKER, 1)[1].strip()
    return text.strip()


def ignore_generated_dirs(_dir: str, names: list[str]) -> set[str]:
    return {name for name in names if name in IGNORED_COPY_NAMES}


def copy_task(source_task: Path, dest_task: Path, overwrite: bool) -> None:
    if dest_task.exists():
        if not overwrite:
            raise FileExistsError(
                f"Destination already exists: {dest_task}. "
                "Use --overwrite or choose a new --output-root."
            )
        shutil.rmtree(dest_task)
    shutil.copytree(source_task, dest_task, ignore=ignore_generated_dirs)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_claude_on_task(
    source_task: Path,
    output_root: Path,
    claude_bin: str,
    model: str | None,
    timeout_sec: int | None,
    dangerously_skip_permissions: bool,
    permission_mode: str,
    allowed_tools: list[str],
    disallowed_tools: list[str],
    overwrite: bool,
    dry_run: bool,
) -> dict:
    task_name = source_task.name
    dest_task = output_root / task_name
    task_logs = output_root / "_logs" / task_name
    task_logs.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now().isoformat(timespec="seconds")
    result = {
        "task": task_name,
        "source_task": str(source_task),
        "dest_task": str(dest_task),
        "status": "started",
        "started_at": started_at,
        "finished_at": None,
        "elapsed_sec": None,
        "returncode": None,
        "claude_returncode": None,
        "error": None,
    }

    t0 = time.perf_counter()
    try:
        copy_task(source_task, dest_task, overwrite=overwrite)
        instruction_path = dest_task / "instruction.md"
        workspace = dest_task / "environment" / "workspace"
        if not instruction_path.is_file():
            raise FileNotFoundError(f"Missing instruction.md: {instruction_path}")
        if not workspace.is_dir():
            raise FileNotFoundError(f"Missing workspace dir: {workspace}")

        prompt = read_prompt(instruction_path)
        (task_logs / "prompt.md").write_text(prompt + "\n", encoding="utf-8")

        cmd = [
            claude_bin,
            "--print",
        ]
        if dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        else:
            cmd.extend(["--permission-mode", permission_mode])
            if allowed_tools:
                cmd.extend(["--allowedTools", *allowed_tools])
            if disallowed_tools:
                cmd.extend(["--disallowedTools", *disallowed_tools])
        if model:
            cmd.extend(["--model", model])

        result["command"] = cmd
        result["cwd"] = str(workspace)
        result["dangerously_skip_permissions"] = dangerously_skip_permissions
        result["permission_mode"] = "bypassPermissions" if dangerously_skip_permissions else permission_mode

        if dry_run:
            result["status"] = "dry_run"
            result["returncode"] = 0
            (task_logs / "claude_stdout.log").write_text(
                "[DRY-RUN] " + shlex.join(cmd) + "\n", encoding="utf-8"
            )
            (task_logs / "claude_stderr.log").write_text("", encoding="utf-8")
            return result

        env = os.environ.copy()
        env["IS_SANDBOX"] = "1"

        with (task_logs / "claude_stdout.log").open("w", encoding="utf-8") as stdout, (
            task_logs / "claude_stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                cwd=workspace,
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout_sec,
                check=False,
            )
        result["claude_returncode"] = completed.returncode
        if completed.returncode != 0:
            result["returncode"] = completed.returncode
            result["status"] = "claude_fail"
            result["error"] = "claude_failed"
            return result

        result["returncode"] = 0
        result["status"] = "generated"
        return result
    except subprocess.TimeoutExpired as exc:
        result["status"] = "timeout"
        result["error"] = str(exc)
        result["returncode"] = 124
        return result
    except Exception as exc:
        result["status"] = "error"
        result["error"] = repr(exc)
        result["returncode"] = 1
        return result
    finally:
        result["finished_at"] = datetime.now().isoformat(timespec="seconds")
        result["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        write_json(task_logs / "status.json", result)


def get_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Copy Harbor python-XXX tasks to a model directory and run "
            "Claude Code in each copied environment/workspace. This script "
            "does not run tests; use test_generated_code.py for evaluation."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Original harbor/python directory.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Run output directory. Default: "
            "<repo>/eval_results/harbor_python/claude_runs/<model>."
        ),
    )
    parser.add_argument("--start", type=int, default=1, help="First task number.")
    parser.add_argument("--end", type=int, default=999, help="Last task number.")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated task list, e.g. 004,045,python-200.",
    )
    parser.add_argument(
        "--skip",
        type=str,
        default="",
        help="Comma-separated task list to skip.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of selected tasks, useful for smoke tests.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of Claude processes to run in parallel. Default: 1.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=7200,
        help="Timeout per Claude task. Use 0 for no timeout.",
    )
    parser.add_argument(
        "--claude-bin",
        type=str,
        default="claude",
        help="Claude CLI executable.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Optional Claude model/alias, e.g. sonnet or opus.",
    )
    parser.add_argument(
        "--dangerously-skip-permissions",
        action="store_true",
        help=(
            "Pass --dangerously-skip-permissions to Claude. By default this "
            "script allows broad tools but keeps cd/pushd/pip deny rules. "
            "True danger mode bypasses those permission checks."
        ),
    )
    parser.add_argument(
        "--permission-mode",
        type=str,
        default="acceptEdits",
        help=(
            "Claude permission mode used when --dangerously-skip-permissions "
            "is not set. Default: acceptEdits."
        ),
    )
    parser.add_argument(
        "--allowed-tools",
        type=str,
        default=None,
        help=(
            "Comma-separated Claude tools allowed in non-danger mode. "
            "Default allows file reads/edits plus broad Bash/PowerShell usage. "
            "Use an empty string to pass no explicit allow list."
        ),
    )
    parser.add_argument(
        "--disallowed-tools",
        type=str,
        default=None,
        help=(
            "Comma-separated Claude tools denied in non-danger mode. "
            "Default denies cd/pushd and pip."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite copied task directories if they already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Copy tasks and write prompts/logs, but do not call Claude.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = get_cli().parse_args(argv)
    source_root = args.source_root.resolve()
    if not source_root.is_dir():
        print(f"ERROR: source root does not exist: {source_root}", file=sys.stderr)
        return 2
    if args.jobs < 1:
        print("ERROR: --jobs must be >= 1", file=sys.stderr)
        return 2

    model_output_name = model_dir_name(args.model)
    if args.output_root is None:
        output_root = DEFAULT_OUTPUT_BASE / model_output_name
    else:
        output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "_logs").mkdir(parents=True, exist_ok=True)

    only = parse_task_list(args.only)
    skip = parse_task_list(args.skip)
    tasks = discover_tasks(source_root, args.start, args.end, only, skip)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        print("ERROR: no tasks selected", file=sys.stderr)
        return 2

    allowed_tools = parse_tool_list(args.allowed_tools, DEFAULT_ALLOWED_TOOLS)
    disallowed_tools = parse_tool_list(
        args.disallowed_tools,
        DEFAULT_DISALLOWED_TOOLS,
    )

    config = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "selected_tasks": [task.name for task in tasks],
        "jobs": args.jobs,
        "timeout_sec": None if args.timeout_sec == 0 else args.timeout_sec,
        "claude_bin": args.claude_bin,
        "model": args.model or None,
        "model_output_name": model_output_name,
        "dangerously_skip_permissions": args.dangerously_skip_permissions,
        "permission_mode": (
            "bypassPermissions"
            if args.dangerously_skip_permissions
            else args.permission_mode
        ),
        "allowed_tools": allowed_tools,
        "disallowed_tools": disallowed_tools,
        "dry_run": args.dry_run,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(output_root / "_logs" / "run_config.json", config)

    print(f"source_root={source_root}")
    print(f"output_root={output_root}")
    print(f"model={args.model or 'claude-default'}")
    print(f"dangerously_skip_permissions={args.dangerously_skip_permissions}")
    print(f"tasks={len(tasks)}")
    print(f"jobs={args.jobs}")
    print(f"dry_run={args.dry_run}")

    timeout_sec = None if args.timeout_sec == 0 else args.timeout_sec
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        future_to_task = {
            executor.submit(
                run_claude_on_task,
                task,
                output_root,
                args.claude_bin,
                args.model or None,
                timeout_sec,
                args.dangerously_skip_permissions,
                args.permission_mode,
                allowed_tools,
                disallowed_tools,
                args.overwrite,
                args.dry_run,
            ): task
            for task in tasks
        }
        for future in as_completed(future_to_task):
            result = future.result()
            results.append(result)
            print(
                f"[{len(results)}/{len(tasks)}] "
                f"{result['task']} {result['status']} "
                f"claude={result['claude_returncode']} "
                f"elapsed={result['elapsed_sec']}s"
            )

    results.sort(key=lambda item: item["task"])
    write_json(output_root / "_logs" / "summary.json", {"results": results})
    with (output_root / "_logs" / "summary.tsv").open("w", encoding="utf-8") as f:
        f.write("task\tstatus\treturncode\tclaude_returncode\telapsed_sec\tdest_task\terror\n")
        for item in results:
            f.write(
                f"{item['task']}\t{item['status']}\t{item['returncode']}\t"
                f"{item.get('claude_returncode')}\t"
                f"{item['elapsed_sec']}\t{item['dest_task']}\t"
                f"{item.get('error') or ''}\n"
            )

    failed = [
        item for item in results
        if item["status"] not in {"generated", "dry_run"}
    ]
    print(f"summary={output_root / '_logs' / 'summary.tsv'}")
    print(f"failed={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
