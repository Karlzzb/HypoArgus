# HypoArgus V1 API E2E 测试报告

测试日期：2026-07-20；平台：Windows / Python 3.12.6。

## 覆盖范围

- multipart 创建任务、202 立即返回、PDF/业务参数校验、用户所有权
- 后台 Job、ProgramContext 贯穿、HITL-1 自动接受、HITL-2 暂停
- 四阶段 started/progress/completed、result_ready/job_completed
- durable 业务 WS 回放、event_seq 顺序、业务事件白名单、WS 断开不影响任务
- outline/document/diagnoses/revisions/sources 三列 DTO 投影
- ACCEPT、EDIT、REJECT 到现有 HITL-2 Op 的逐条映射、重复提交拦截
- 服务重启后从 Session metadata、Checkpoint、Trace 重建 `RESULT_READY` job
- Structured SCALAR/LIST/TABLE、分页、TTL、Decimal/date/datetime JSON、删除与失败清理
- `structured_result_id → candidate metadata → CitationProvenance → Source → result` 透传
- 指定测试 Redis 的真实写入、读取、计数、TTL 与清理
- 旧 `/api/agent/*` 文档、运行接口及 HITL-2 回归

## 已执行命令与结果

```text
python -m pytest tests/test_result_projector.py tests/test_talent_program_api.py \
  tests/test_structured_snapshot_redis.py -q
11 passed

python -m pytest tests/test_api_documents.py tests/test_api_run.py \
  tests/test_result_projector.py tests/test_talent_program_api.py \
  tests/test_structured_snapshot_redis.py tests/test_hitl2.py -q
46 passed

python -m pytest tests/smoke/test_redis_test_env.py -rsv
1 passed（测试 Redis 10.15.231.89:6379/2）

python -m ruff check <本次涉及文件>
passed

python -m compileall -q src scripts
passed
```

HTTP/WS E2E 使用 FastAPI/Starlette 的真实 ASGI TestClient：创建 job 后等待 `RESULT_READY`，
重新连接 WS 回放到 `result_ready`，GET result 校验三列 DTO，再混合提交 ACCEPT/EDIT/REJECT，
验证生产 HITL-2 payload 和 `COMPLETED`。WS 测试没有 Mock 路由函数，仅替换不可控 LLM、PDF
解析器与检索图，符合可重复 E2E 边界。另有一项使用真实 `Orchestrator + InMemorySaver +
HypoArgusSerializer + interrupt/Command(resume)`，验证 HITL-1 自动 ACCEPT、HITL-2 暂停、PASS
恢复以及终稿字节正确，不只是 Fake Engine。

## 测试 Redis 结果

仅连接需求指定测试库 DB 2。测试使用隔离前缀 `hypoargus:structured:smoke` 与随机 ID，TTL
120 秒；校验后在 `finally` 删除 meta/pages。没有连接、写入或清理生产 Redis。凭据未写入测试
源码或日志。

验证内容：PING；TABLE 3 行/2 列/2 页；meta 读回一致；第 2 页内容一致；清理成功。

## 全仓回归审计

全仓共收集 488 项。未加选择器的运行会启用本机 `.env` 中真实模型配置，因此不是纯离线回归；
已分组验证本次交付及直接旧接口依赖。另发现两项交付前已经存在、与 V1 API 无关的契约问题：

1. `test_merge_unverified_argument_with_hypotheses_conservative_keep` 仍期望 UNVERIFIED 保守 KEEP，
   当前 Agent 实现则按此前重写修复让 `UNVERIFIED × SUPPORTED` 激活重写；代码注释也明确是新行为。
2. `test_parser.py` 名义上注入 `FakeLlmClient`，但当前 parser 实现明确忽略该 seam 并自行创建真实
   DashScope 模型，导致离线全仓回归触网并可能长时间等待。10 秒诊断栈已确认卡在真实 HTTP 响应。

这两项未通过削弱已完成 Agent 行为来“改绿”。它们不影响本次新增 API/WS/Redis 测试结果，但应在
后续统一 Agent 基线时更新旧断言，或恢复 parser 的可注入离线 seam。

## 已知部署要求

- Python 依赖新增 `python-multipart` 与 `redis[hiredis]>=5,<6`。
- 部署必须配置 PostgreSQL、PDF 解析服务和 Structured Redis 环境变量。
- Structured Redis 未配置或写入失败时采取 fail-closed：对应 Structured candidate 不进入最终
  sources，绝不返回悬空 `structured_result_id`。
- 生产 Redis 只可使用 `scripts/check_prod_redis_config.py` 做只读 PING；脚本不写 key。
- Starlette TestClient 当前提示其 `httpx` 兼容层将弃用，仅是第三方 warning，不影响 API 行为。
