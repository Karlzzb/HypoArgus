# HypoArgus 安装部署文档

本文面向运维与集成人员,描述如何从零把 HypoArgus(论证驱动型文档修订多智能体系统)安装并运行起来。
系统架构:Python 3.11 + FastAPI 后端(`src/api_layer/`)+ React/Vite 前端(`web/`),状态持久化依赖 PostgreSQL。
与业务系统的 HTTP 对接接口约定见 [`docs/API.md`](API.md)。

## 1. 环境要求

| 组件 | 要求 | 说明 |
|---|---|---|
| Python | ≥ 3.11 | `pyproject.toml` `requires-python`;项目约定统一在 conda 环境 `HypoArgus` 中运行 |
| conda | 任意近期版本 | 所有安装/运行/测试用 `conda run -n HypoArgus ...` |
| PostgreSQL | 可达实例 | LangGraph checkpointer + 控制面 side-meta 表 + `trace_events` 事件表;**两条后端路径(真实/fake)都是硬依赖** |
| Node.js + pnpm | Node ≥ 20(实测 v24),pnpm | 仅前端需要;`web/` 为 Vite 5 + React 18 |
| DashScope API key | 真实后端必需 | 四条 LLM 注入点(解析/假说生成/裁决/重写)默认走 DashScope `qwen-max` |
| 检索凭证 | 可选(真实检索) | Volcano Web 搜索 + 毕昇知识库,缺失则检索降级为空 citations |
| Langfuse | 可选 | 三变量齐全才启用;缺失自动降级、不阻塞 |

## 2. 安装步骤

### 2.1 后端

```bash
# 1. 创建并进入 conda 环境(Python 3.11)
conda create -n HypoArgus python=3.11 -y

# 2. 仓库根下可编辑安装(含开发工具链)
conda run -n HypoArgus pip install -e ".[dev]"
```

源码为扁平 src 布局(ADR-0014):`package-dir = {"" = "src"}`,顶层裸名导入 `domain` / `agents` / `infra` / `runtime` / `api_layer`。
vendored 检索子智能体以 `search_agent` 顶层包一并被发现(`pyproject.toml:73`)。

### 2.2 环境变量(`.env`)

```bash
cp .env.example .env   # 已 gitignore,切勿提交真实密钥
```

按 `.env.example` 注释填写。关键变量:

| 变量 | 必选性 | 含义 |
|---|---|---|
| `HYPOARGUS_PG_DSN` | **必选** | Postgres DSN,例 `postgresql://user:pass@host:5432/postgres?sslmode=prefer`;也可用 `HYPOARGUS_PG_HOST/_PORT/_USER/_PASSWORD/_DB` 分项组合(`src/runtime/checkpoint.py:182`) |
| `DASHSCOPE_API_KEY` | 真实后端必选 | 主智能体 LLM 凭证 |
| `DASHSCOPE_MODEL` | 可选 | 覆盖默认 `qwen-max` |
| `<NODE>_LLM_KEY/_BASE_URL/_MODEL` | 可选 | 按节点(PARSE/HYPOTHESIS/JUDGMENT/REWRITE/SEARCH_AGENT)覆盖模型/网关,未配置回退主智能体 DashScope |
| `LANGFUSE_SECRET_KEY` / `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_BASE_URL` | 可选 | 三者须同时齐全才启用可观测性;缺任一即不注入 trace callback |
| `VOLCANO_SEARCH_API_KEY` / `BISHENG_BASE_URL` 等 | 可选 | 真实检索后端;完整键表见 `src/infra/search_agent_vendor/search_agent.env.example` |

真实检索另需把检索子智能体的 env 文件就位:

```bash
cp src/infra/search_agent_vendor/search_agent.env.example \
   src/infra/search_agent_vendor/search_agent/.env    # *.env 已 gitignore
```

检索凭证缺失时系统不报错,检索降级为空 citations、judgment 空裁决、终稿逐字节等于原文。

### 2.3 数据库初始化

无需手工建表。
启动时幂等建表(`CREATE TABLE IF NOT EXISTS`):

- LangGraph `AsyncPostgresSaver.setup()` — 图状态 checkpoint 表;
- `src/api_layer/schema.sql` — `pause_meta` / `session_owner` / `session_locks` 三张控制面 side-meta 表;
- `src/api_layer/trace_events.sql` — `trace_events` 显示层事件表。

只需保证 DSN 指向的库可连、账号有建表权限。

### 2.4 前端

```bash
cd web && pnpm install
```

已知坑:pnpm 11 的 deps-check 会卡 `pnpm run`,前端质量门/E2E 请用 `./node_modules/.bin/*` 直调(如 `./node_modules/.bin/vite`、`./node_modules/.bin/eslint src`)。

## 3. 启动方式

### 3.1 一键启动(推荐,开发/演示)

```bash
scripts/dev-serve.sh            # 默认:真实 DashScope 后端(消耗 token),vite 绑 0.0.0.0
scripts/dev-serve.sh --fake     # fake 后端(零 token、确定性),仅 UI/WS/HITL 通路最小化验证
scripts/dev-serve.sh --local    # vite 只绑 127.0.0.1,不暴露到 tailnet
scripts/dev-serve.sh --port 5173
```

脚本行为(`scripts/dev-serve.sh`):

1. 前置检查 conda / tailscale(仅只读查询)/ `.env` / 端口占用;
2. source `.env` 并对 Postgres 做 TCP 可达性预检,失败即退出;
3. 启动后端:真实模式跑 `python -m api_layer.server`(端口 8000),fake 模式跑 `e2e/dev_server.py`(端口 8001);后端始终只绑 `127.0.0.1`;
4. 轮询 `GET /api/agent/graph` 等后端就绪(~20s 超时);
5. 启动 vite(默认 5173),代理 `/api` 与 `/ws` 到后端并自动注入 `X-User-Id: dev-user`;
6. 打印本机 / tailnet 访问地址;Ctrl-C 优雅停止整棵进程树。

**网络配置零改动是硬约束**:脚本对 tailscale 只做只读查询,不运行 `tailscale up/serve/funnel`,不改防火墙/路由,不需要 root。

### 3.2 仅后端(供业务系统对接)

```bash
conda run -n HypoArgus python -m api_layer.server   # 监听 127.0.0.1:8000
```

组装入口为 `src/api_layer/server.py:serve()`:真实四 LLM 注入点(seam)+ 真实检索运行时 + Postgres checkpointer/session-cache/trace-store + WS-sender + `/health` `/metrics` 运维端点 + 后台 sweep 循环。
生产形态预期置于 Nginx 之后,由 Nginx 注入 `X-User-Id` 头并反代 `/api` 与 `/ws`(鉴权模型见 API 文档 §2)。
需要绑其他地址/端口时调用 `serve(host=..., port=...)` 封装自己的入口。

### 3.3 CLI 单文档全流程(无 HTTP)

```bash
conda run -n HypoArgus python -m runtime.run_real input.txt -o final.md
```

### 3.4 前端生产构建

```bash
cd web && ./node_modules/.bin/tsc --noEmit && ./node_modules/.bin/vite build   # 产物在 web/dist/
```

产物为纯静态文件,由 Nginx 等静态服务托管,并将 `/api`、`/ws` 反代到后端。

## 4. 验证部署

```bash
# 健康检查(server.py 入口挂载)
curl http://127.0.0.1:8000/health
# → {"db": "ok", "active_sessions": 0, "active_locks": 0, "ws_connections": 0}

# 图结构(就绪探针,两条后端路径都有)
curl http://127.0.0.1:8000/api/agent/graph

# Prometheus 指标
curl http://127.0.0.1:8000/metrics
```

端到端联网自检(smoke test):发起一次 fresh run(消耗 token;零 token 请用 `--fake` 后端):

```bash
curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H 'X-User-Id: u1' -H 'Content-Type: application/json' \
  -d '{"session_id":"smoke-1","document":"这是一段待修订的测试文本。"}'
```

预期返回 `status: "NEED_HUMAN_INPUT"`(hitl1 暂停)。

## 5. 质量门(开发安装后自检)

```bash
conda run -n HypoArgus ruff check src tests
conda run -n HypoArgus mypy --strict src
conda run -n HypoArgus pytest -m "not real_llm" -q   # 离线门,~2min,需可达 PG
```

注意:不强制 `ruff format`(不重排既有文件);真实 LLM 套件(`real_llm` 标记)需凭证、单独按需跑。

## 6. 运维要点

| 项 | 值 | 出处 |
|---|---|---|
| 单请求全局超时 | 1800s(`GRAPH_TIMEOUT` 降级超时) | `src/api_layer/run.py:69` |
| HITL 断点 TTL | 30min,超时 `PAUSE_EXPIRED` | `src/api_layer/errors.py:37` |
| 执行锁 TTL | 900s(心跳续期),孤儿由后台 sweep 清扫 | `src/api_layer/schema.sql:35` |
| 活跃会话上限 | 100,超限 `SESSION_LIMIT` | `src/api_layer/run.py:65` |
| WS 心跳 | 30s 无数据帧发 `heartbeat` | `src/api_layer/ws.py:62` |
| 可见性配置 | `config/visibility.yaml`,改文件即生效、不重启 | `config/visibility.yaml` |

单实例部署(一期);跨实例扇出属二期,勿起多副本共享同一 PG 的 WS 推送。
仓库当前无 Docker/systemd 等生产部署脚本;生产化需自行封装(建议 systemd unit 包 `conda run -n HypoArgus python -m api_layer.server` + Nginx 反代)。
