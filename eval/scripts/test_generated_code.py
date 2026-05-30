#!/usr/bin/env python3
"""Evaluate generated Harbor Python task workspaces."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_BASE = REPO_ROOT / "eval_results" / "harbor_python" / "claude_runs"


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


def discover_tasks(
    generated_root: Path,
    start: int,
    end: int,
    only: set[str],
    skip: set[str],
) -> list[Path]:
    tasks = sorted(
        p for p in generated_root.glob("python-[0-9][0-9][0-9]")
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


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_reward(log_dir: Path, passed: bool) -> None:
    reward_dir = log_dir / "verifier"
    reward_dir.mkdir(parents=True, exist_ok=True)
    reward = {
        "score": 1.0 if passed else 0.0,
        "status": "pass" if passed else "fail",
        "failures": [] if passed else ["test_failed"],
    }
    write_json(reward_dir / "reward.json", reward)
    (reward_dir / "reward.txt").write_text(
        "1.0\n" if passed else "0.0\n", encoding="utf-8"
    )


def run_tests_on_task(
    generated_task: Path,
    logs_root: Path,
    python_bin: str,
    timeout_sec: int | None,
    dry_run: bool,
) -> dict:
    task_name = generated_task.name
    task_logs = logs_root / task_name
    task_logs.mkdir(parents=True, exist_ok=True)
    workspace = generated_task / "environment" / "workspace"
    tests_dir = generated_task / "tests"
    test_main = tests_dir / "test_main.py"

    started_at = datetime.now().isoformat(timespec="seconds")
    result = {
        "task": task_name,
        "generated_task": str(generated_task),
        "status": "started",
        "started_at": started_at,
        "finished_at": None,
        "elapsed_sec": None,
        "returncode": None,
        "error": None,
    }
    t0 = time.perf_counter()

    try:
        if not workspace.is_dir():
            raise FileNotFoundError(f"Missing workspace dir: {workspace}")
        if not test_main.is_file():
            raise FileNotFoundError(f"Missing test_main.py: {test_main}")

        env = os.environ.copy()
        previous_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(workspace)
            if not previous_pythonpath
            else str(workspace) + os.pathsep + previous_pythonpath
        )

        cmd = [python_bin, str(test_main)]
        result["command"] = cmd
        result["cwd"] = str(workspace)
        result["test_dir"] = str(tests_dir)
        result["workspace"] = str(workspace)

        header = "\n".join(
            [
                "==========================================",
                "  Harbor Test Runner",
                "  Test dir:  /tests",
                "  Workspace: /app/workspace",
                f"  Local test dir:  {tests_dir}",
                f"  Local workspace: {workspace}",
                "==========================================",
                "",
            ]
        )

        if dry_run:
            result["status"] = "dry_run"
            result["returncode"] = 0
            (task_logs / "test_stdout.log").write_text(
                header
                + "[DRY-RUN] PYTHONPATH="
                + str(workspace)
                + " "
                + " ".join(cmd)
                + "\n",
                encoding="utf-8",
            )
            (task_logs / "test_stderr.log").write_text("", encoding="utf-8")
            return result

        with (task_logs / "test_stdout.log").open("w", encoding="utf-8") as stdout, (
            task_logs / "test_stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            stdout.write(header)
            stdout.flush()
            completed = subprocess.run(
                cmd,
                text=True,
                cwd=workspace,
                env=env,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout_sec,
                check=False,
            )
        result["returncode"] = completed.returncode
        result["status"] = "pass" if completed.returncode == 0 else "fail"
        write_reward(task_logs, passed=completed.returncode == 0)
        return result
    except subprocess.TimeoutExpired as exc:
        result["status"] = "timeout"
        result["error"] = str(exc)
        result["returncode"] = 124
        write_reward(task_logs, passed=False)
        return result
    except Exception as exc:
        result["status"] = "error"
        result["error"] = repr(exc)
        result["returncode"] = 1
        write_reward(task_logs, passed=False)
        return result
    finally:
        result["finished_at"] = datetime.now().isoformat(timespec="seconds")
        result["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        write_json(task_logs / "test_status.json", result)


def get_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run tests/test_main.py against generated Harbor python-XXX "
            "task workspaces."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="Model output directory name used by gencode.py, e.g. sonnet.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Generated model directory. Default: "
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
        help="Number of test processes to run in parallel. Default: 1.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=3000,
        help="Timeout for test_main.py. Use 0 for no timeout.",
    )
    parser.add_argument(
        "--python-bin",
        type=str,
        default=sys.executable,
        help="Python executable used to run tests. Default: current Python.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write planned test commands without running test_main.py.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = get_cli().parse_args(argv)
    if args.jobs < 1:
        print("ERROR: --jobs must be >= 1", file=sys.stderr)
        return 2

    model_output_name = model_dir_name(args.model)
    if args.output_root is None:
        output_root = DEFAULT_OUTPUT_BASE / model_output_name
    else:
        output_root = args.output_root.resolve()
    if not output_root.is_dir():
        print(f"ERROR: generated output root does not exist: {output_root}", file=sys.stderr)
        return 2

    logs_root = output_root / "_logs"
    logs_root.mkdir(parents=True, exist_ok=True)

    only = parse_task_list(args.only)
    skip = parse_task_list(args.skip)
    tasks = discover_tasks(output_root, args.start, args.end, only, skip)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    if not tasks:
        print("ERROR: no generated tasks selected", file=sys.stderr)
        return 2

    timeout_sec = None if args.timeout_sec == 0 else args.timeout_sec
    config = {
        "output_root": str(output_root),
        "selected_tasks": [task.name for task in tasks],
        "jobs": args.jobs,
        "timeout_sec": timeout_sec,
        "python_bin": args.python_bin,
        "model": args.model or None,
        "model_output_name": model_output_name,
        "dry_run": args.dry_run,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(logs_root / "test_config.json", config)

    print(f"output_root={output_root}")
    print(f"model={args.model or 'claude-default'}")
    print(f"tasks={len(tasks)}")
    print(f"jobs={args.jobs}")
    print(f"dry_run={args.dry_run}")

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        future_to_task = {
            executor.submit(
                run_tests_on_task,
                task,
                logs_root,
                args.python_bin,
                timeout_sec,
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
                f"returncode={result['returncode']} "
                f"elapsed={result['elapsed_sec']}s"
            )

    results.sort(key=lambda item: item["task"])
    write_json(logs_root / "test_summary.json", {"results": results})
    with (logs_root / "test_summary.tsv").open("w", encoding="utf-8") as f:
        f.write("task\tstatus\treturncode\telapsed_sec\tgenerated_task\terror\n")
        for item in results:
            f.write(
                f"{item['task']}\t{item['status']}\t{item['returncode']}\t"
                f"{item['elapsed_sec']}\t{item['generated_task']}\t"
                f"{item.get('error') or ''}\n"
            )

    failed = [
        item for item in results
        if item["status"] not in {"pass", "dry_run"}
    ]
    print(f"summary={logs_root / 'test_summary.tsv'}")
    print(f"failed={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
