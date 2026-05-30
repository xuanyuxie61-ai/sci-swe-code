# Harbor Python Tasks

这里存放 Harbor Python benchmark 的任务目录。每个任务目录都是一个独立评测单元。

## 结构

```text
python-XXX/
  instruction.md
  task.toml
  environment/
    Dockerfile
    workspace/
  tests/
    test_main.py
```

`instruction.md` 中 `## 要求` 后面的内容会作为 Claude Code 的 prompt。`environment/workspace` 是 Claude 进入并修改的工作目录，`tests/test_main.py` 是对应测试文件。

当前共有 197 个任务目录。`python-003`、`python-076`、`python-090` 不在当前数据集中。

## 评测入口

从仓库根目录运行：

```bash
python eval/scripts/validate_harbor.py
python eval/scripts/gencode.py --model sonnet --only 004 --dry-run --overwrite
```

正式生成时去掉 `--dry-run`。生成结果默认按模型写入 `eval_results/harbor_python/claude_runs/<model>/`。

评测生成结果时运行：

```bash
python eval/scripts/test_generated_code.py --model sonnet --only 004
```

评测脚本会直接运行复制目录里的 `tests/test_main.py`；如果测试返回 0，任务记为 `pass`，否则记为 `fail`。评测不会进入 Docker。
