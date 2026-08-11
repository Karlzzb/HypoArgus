# HypoArgus

论证驱动型文档修订多智能体系统。

## 开发环境与工具链

### Python 运行命令

**强制使用 `uv run` 运行所有 Python 命令**，包括：

- 测试：`uv run pytest tests/`
- 类型检查：`uv run mypy src/`
- Lint：`uv run ruff check src/`
- 任何 Python 脚本：`uv run python script.py`

**禁止直接使用 `python3.11` 或 `python`**。项目使用 `uv` 管理依赖和虚拟环境。

### Issue tracker

Issues live as GitHub issues in `Karlzzb/HypoArgus` (use `gh`); external PRs are **not** a triage surface. See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical roles map 1:1 to GitHub labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout: `CONTEXT.md` at the repo root is the ubiquitous-language glossary; `docs/adr/` holds architectural decisions. Skills read these before exploring. See `docs/agents/domain.md`.
