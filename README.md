# Harbor Python Benchmark

这个仓库存放 Harbor Python 评测数据、Claude Code 生成脚本和独立评测脚本。每个任务都是独立的 `python-XXX` 目录。

## 目录结构

```text
harbor/python/
  python-001/
    instruction.md
    task.toml
    environment/
      Dockerfile
      workspace/
    tests/
      test_main.py
eval/scripts/
  gencode.py
  test_generated_code.py
  validate_harbor.py
```

当前数据集包含 197 个任务目录：`python-001` 到 `python-200` 中缺少 `python-003`、`python-076`、`python-090`，这是当前数据的已知状态。

## 验证数据完整性

```bash
cd <repo-root>
python eval/scripts/validate_harbor.py
```

验证脚本会检查每个任务是否包含：

- `instruction.md`
- `task.toml`
- `environment/Dockerfile`
- `environment/workspace`
- `tests/test_main.py`

`solution` 目录不会被要求存在，也不会影响验证结果。

## 生成修复代码

`gencode.py` 只负责复制任务并调用 Claude Code 生成/修复代码，不运行测试。

默认情况下，`gencode.py` 不使用 Claude 的 true danger 模式。它采用“宽权限 + 明确 deny”的方式：

- 允许 Claude 读写文件。
- 允许 Claude 使用 `Bash(*)` 运行命令，包括 Python 代码。
- 禁止 `cd`、`pushd`，避免通过切换目录离开当前 workspace。
- 禁止包含 `pip` 的命令，避免安装包或改变环境。

这更接近“权限尽量全给，但不允许切目录和安装包”的需求。

注意：真正的 `--dangerously-skip-permissions` 会绕过权限检查，因此不能可靠保留 deny 规则。只有你明确接受这个风险时，才显式加 `--dangerously-skip-permissions`。

先做一次 dry-run，确认任务选择、复制目录、prompt 和日志路径都正常：

```bash
python eval/scripts/gencode.py --model sonnet --only 004 --dry-run --overwrite
```

正式生成单个任务：

```bash
python eval/scripts/gencode.py --model sonnet --only 004 --overwrite
```

正式生成全部任务：

```bash
python eval/scripts/gencode.py --model sonnet --start 1 --end 200 --jobs 1
```

并行生成：

```bash
python eval/scripts/gencode.py --model sonnet --start 1 --end 200 --jobs 4
```

不推荐默认使用 true danger。如果确实要完全跳过权限检查，可以显式运行：

```bash
python eval/scripts/gencode.py \
  --model sonnet \
  --only 004 \
  --overwrite \
  --dangerously-skip-permissions
```

但这种模式下，`cd`、`pushd`、`pip` 的 deny 规则不能可靠生效。

默认输出目录不带时间戳，按模型归档：

```text
eval_results/harbor_python/claude_runs/<model>/
```

例如：

```text
eval_results/harbor_python/claude_runs/
  sonnet/
    python-004/
    _logs/
  opus/
    python-004/
    _logs/
```

同一个模型目录下重新生成同一个任务时，如果目标 `python-XXX` 已存在，需要加 `--overwrite` 覆盖；否则脚本会报错，避免误覆盖已有结果。

## 评测生成代码

`test_generated_code.py` 只负责评测已经生成好的代码。它不会调用 Claude，也不会进入 Docker。

评测单个任务：

```bash
python eval/scripts/test_generated_code.py --model sonnet --only 004
```

评测全部任务：

```bash
python eval/scripts/test_generated_code.py --model sonnet --start 1 --end 200 --jobs 1
```

并行评测：

```bash
python eval/scripts/test_generated_code.py --model sonnet --start 1 --end 200 --jobs 4
```

评测脚本会在本机直接运行：

```bash
PYTHONPATH=<generated-task>/environment/workspace \
  python <generated-task>/tests/test_main.py
```

这一步等价于容器里的：

```bash
PYTHONPATH=/app/workspace python /tests/test_main.py
```

但不会启动或进入 Docker。

## 生成逻辑

`gencode.py` 对每个任务执行：

1. 从 `harbor/python/python-XXX` 复制任务到 `eval_results/harbor_python/claude_runs/<model>/python-XXX`。
2. 复制时忽略缓存目录和 `solution` 目录，避免把答案带进生成副本。
3. 读取 `instruction.md` 中 `## 要求` 后面的内容作为 prompt。
4. 在复制后的 `python-XXX/environment/workspace` 下运行 Claude：

   ```bash
   IS_SANDBOX=1 claude --print --permission-mode acceptEdits \
     --allowedTools Read Edit MultiEdit Write Glob Grep LS 'Bash(*)' 'PowerShell(*)' \
     --disallowedTools 'Bash(cd*)' 'Bash(* cd*)' 'Bash(pushd*)' 'Bash(* pushd*)' 'Bash(*pip*)' ... \
     --model <model>
   ```

   如果显式传入 `--dangerously-skip-permissions`，则运行：

   ```bash
   IS_SANDBOX=1 claude --print --dangerously-skip-permissions --model <model>
   ```

如果没有传 `--model`，则不向 Claude CLI 传 model 参数，输出目录使用 `claude-default`。

默认 deny 规则包括：

```json
{
  "deny": [
    "Bash(cd*)",
    "Bash(* cd*)",
    "Bash(pushd*)",
    "Bash(* pushd*)",
    "Bash(*pip*)",
    "PowerShell(Set-Location*)",
    "PowerShell(* Set-Location*)",
    "PowerShell(cd*)",
    "PowerShell(* cd*)",
    "PowerShell(*pip*)"
  ]
}
```

这不是操作系统级沙箱，但可以阻止 Claude Code 通过这些常见命令切换目录或安装包。因为 `gencode.py` 的工作目录已经设置为复制后的 `environment/workspace`，正常读写都应该发生在这个 workspace 内。

原始 `harbor/python` 数据集不会被修改。Claude 只会修改复制出来的 `eval_results/.../python-XXX/environment/workspace`。

## 状态含义

`gencode.py` 的生成状态写在 `_logs/summary.tsv` 和 `_logs/python-XXX/status.json`：

- `generated`：Claude 正常完成，代码已经生成。
- `claude_fail`：Claude CLI 返回非 0，通常是登录、网络、模型参数、命令不存在或超时等基础设施问题。
- `timeout`：Claude 阶段超时。
- `error`：复制目录、读取文件或启动进程等脚本层面异常。
- `dry_run`：只复制和写日志，没有调用 Claude。

`test_generated_code.py` 的评测状态写在 `_logs/test_summary.tsv` 和 `_logs/python-XXX/test_status.json`：

- `pass`：`test_main.py` 返回 0，所有 eval/assert 通过。
- `fail`：`test_main.py` 报错、断言失败或返回非 0。
- `timeout`：测试阶段超时。
- `error`：测试文件缺失、workspace 缺失或启动进程异常。
- `dry_run`：只写计划执行的测试命令，没有运行测试。

正常情况下，Claude CLI 本身很少失败；主要看评测阶段的 `pass/fail`。

## 输出文件

一次生成和评测后，模型目录大致如下：

```text
eval_results/harbor_python/claude_runs/<model>/
  python-XXX/
  _logs/
    run_config.json
    summary.tsv
    summary.json
    test_config.json
    test_summary.tsv
    test_summary.json
    python-XXX/
      prompt.md
      claude_stdout.log
      claude_stderr.log
      status.json
      test_stdout.log
      test_stderr.log
      test_status.json
      verifier/
        reward.json
        reward.txt
```

`summary.tsv` 是生成汇总，`test_summary.tsv` 是评测汇总。测试失败时优先看 `test_stdout.log` 和 `test_stderr.log`。

## 常用参数

### gencode.py 参数

示例：

```bash
python eval/scripts/gencode.py --model sonnet --only 004 --dry-run --overwrite
```

这条命令的意思是：使用 `sonnet` 模型，只处理 `python-004`，先做 dry-run，不真正调用 Claude；如果输出目录里已经有 `python-004` 的副本，则允许删除旧副本后重新复制。

| 参数 | 示例 | 作用 |
|---|---|---|
| `--model` | `--model sonnet` | 传给 Claude CLI 的模型参数，同时默认作为输出目录名。输出目录会是 `eval_results/harbor_python/claude_runs/sonnet/`。如果不传，输出目录用 `claude-default`，并且不向 Claude CLI 传 model。 |
| `--only` | `--only 004,005` | 只生成指定任务。支持 `004`、`python-004` 这种写法。用了 `--only` 后，`--start/--end` 不再决定任务范围。 |
| `--start` | `--start 1` | 选择任务编号范围的起点。只有未使用 `--only` 时生效。 |
| `--end` | `--end 200` | 选择任务编号范围的终点。只有未使用 `--only` 时生效。 |
| `--skip` | `--skip 001,002` | 跳过指定任务。可和 `--only` 或 `--start/--end` 一起使用。 |
| `--limit` | `--limit 10` | 只取筛选后前 N 个任务，适合先做小规模冒烟测试。 |
| `--jobs` | `--jobs 4` | 并行运行 Claude 的任务数。机器资源、Claude 限流和网络不稳定时不要开太大。 |
| `--timeout-sec` | `--timeout-sec 7200` | 每个 Claude 任务的最长运行时间，单位秒。设为 `0` 表示不限制。 |
| `--output-root` | `--output-root /tmp/run1` | 手动指定生成结果目录。指定后不再使用默认的 `<model>` 目录。 |
| `--overwrite` | `--overwrite` | 如果输出目录里已经存在同名任务副本，例如 `claude_runs/sonnet/python-004/`，先删除这个副本再重新复制和生成。它**不会覆盖原始数据集** `harbor/python/python-004/`。不加这个参数时，目标副本已存在会直接报错，防止误删已有生成结果。 |
| `--dry-run` | `--dry-run` | 只复制任务、写 prompt 和日志，不真正调用 Claude。适合检查路径、任务选择和最终 Claude 命令。 |
| `--claude-bin` | `--claude-bin claude` | 指定 Claude CLI 可执行文件路径或命令名。默认是 `claude`。 |
| `--permission-mode` | `--permission-mode acceptEdits` | 非 true danger 模式下传给 Claude CLI 的权限模式。默认 `acceptEdits`。 |
| `--allowed-tools` | `--allowed-tools "Read,Edit,Bash(*)"` | 非 true danger 模式下允许的 Claude 工具，逗号分隔。默认允许常用读写工具和 `Bash(*)`。传空字符串 `--allowed-tools ""` 表示不传显式 allow list。 |
| `--disallowed-tools` | `--disallowed-tools "Bash(cd*),Bash(*pip*)"` | 非 true danger 模式下禁止的 Claude 工具，逗号分隔。默认禁止 `cd`、`pushd` 和 `pip`。 |
| `--dangerously-skip-permissions` | `--dangerously-skip-permissions` | 显式启用 Claude true danger 模式，跳过权限检查。此时 deny 规则不能可靠生效，不推荐默认使用。 |
| `--source-root` | `--source-root /path/to/harbor/python` | 指定原始任务数据目录。默认是当前仓库的 `harbor/python`。 |

`--overwrite` 最容易误解。它只影响生成目录，例如：

```text
eval_results/harbor_python/claude_runs/sonnet/python-004/
```

它不会删除或修改：

```text
harbor/python/python-004/
```

因为 `gencode.py` 的设计就是先复制到 `eval_results`，然后只让 Claude 修改复制出来的 workspace。

### test_generated_code.py 参数

示例：

```bash
python eval/scripts/test_generated_code.py --model sonnet --only 004
```

这条命令的意思是：评测 `eval_results/harbor_python/claude_runs/sonnet/python-004/` 里的生成结果，不调用 Claude。

| 参数 | 示例 | 作用 |
|---|---|---|
| `--model` | `--model sonnet` | 评测对应模型目录。默认目录是 `eval_results/harbor_python/claude_runs/<model>/`。 |
| `--only` | `--only 004,005` | 只评测指定任务。支持 `004`、`python-004`。 |
| `--start` | `--start 1` | 选择评测任务编号范围的起点。只有未使用 `--only` 时生效。 |
| `--end` | `--end 200` | 选择评测任务编号范围的终点。只有未使用 `--only` 时生效。 |
| `--skip` | `--skip 001,002` | 跳过指定任务。 |
| `--limit` | `--limit 10` | 只取筛选后前 N 个任务，适合先做小规模评测。 |
| `--jobs` | `--jobs 4` | 并行运行测试的进程数。 |
| `--timeout-sec` | `--timeout-sec 3000` | 每个 `test_main.py` 的最长运行时间，单位秒。设为 `0` 表示不限制。 |
| `--python-bin` | `--python-bin /usr/bin/python3` | 指定运行 `test_main.py` 的 Python。默认使用当前运行脚本的 Python。 |
| `--output-root` | `--output-root /tmp/run1` | 指定要评测的生成结果目录。指定后不再使用默认的 `<model>` 目录。 |
| `--dry-run` | `--dry-run` | 只写计划执行的测试命令，不运行 `test_main.py`。 |
