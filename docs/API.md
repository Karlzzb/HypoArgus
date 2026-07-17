# HypoArgus API 对接接口文档

本文面向业务 Java 服务端,描述与 HypoArgus 控制面(FastAPI,默认 `127.0.0.1:8000`)对接的 HTTP / WebSocket 接口约定。
单一事实来源(SSoT)为代码:`src/api_layer/app.py`(路由)、`src/api_layer/run.py`(run 模型)、`src/api_layer/errors.py`(错误码)、`src/api_layer/ws.py`(WS envelope)。
部署与启动见 [`docs/DEPLOYMENT.md`](DEPLOYMENT.md)。

## 1. 总览

HypoArgus 把一次文档修订建模为一个**会话(session)内的图执行**,中途在两个人工确认关卡(HITL)暂停:

```
业务侧                            HypoArgus
  │ POST /api/agent/run (fresh, 带 document)
  │──────────────────────────────────────────▶ 图执行至 hitl1 暂停
  │◀───── NEED_HUMAN_INPUT (node_id=hitl1, detail=切分/论证树)
  │ POST /api/agent/run (resume, human_response)
  │──────────────────────────────────────────▶ 继续执行至 hitl2 暂停
  │◀───── NEED_HUMAN_INPUT (node_id=hitl2, detail=逐段原文×提议)
  │ POST /api/agent/run (resume, human_response)
  │──────────────────────────────────────────▶ 拼装终稿
  │◀───── SUCCESS (final_document)
```

- 交互模型为**同步长轮询**:一次 `POST /api/agent/run` 阻塞至下一个暂停点或终态才返回,全局超时 1800s(`run.py:69`)。Java 侧 HTTP client 读超时须 ≥ 1800s,或自行缩短并处理 `GRAPH_TIMEOUT`。
- 过程可视化(节点进度、LLM 思考流)经 WebSocket 只读尾随,**不承载控制**;断开不影响 run。

## 2. 鉴权与通用约定

- 所有请求(含 WS 握手)必须带 **`X-User-Id`** 头。一期信任反向代理(Nginx)注入,后端不做鉴权,只做归属:`session_id` 首见时绑定该 user;后续不匹配 → `403 FORBIDDEN`。缺头 → HTTP 403 / WS close 4001。
- `session_id` 由调用方生成(任意非空字符串,建议 UUID),是图状态的持久化主键(checkpointer thread_id);同一 session 的 fresh 与所有 resume 必须用同一值。
- Content-Type:`application/json`;文本编码 UTF-8。
- 活跃会话上限 100(近 30min 有活动计为活跃),超限 → `429 SESSION_LIMIT`。

### 2.1 统一错误响应

所有业务错误为 JSON `{"error": "<code>", "message": "<人读补充>"}`(`app.py:159`)。
错误码与 HTTP 状态映射(`errors.py:41`):

| error | HTTP | 场景 | 建议处理 |
|---|---|---|---|
| `PARAM_ERROR` | 400 | 参数违例:`query` 与 `human_response` 同给;fresh 缺 `document`;无断点却 resume;`action` 非法 | 修请求后重试 |
| `FORBIDDEN` | 403 | 缺 `X-User-Id` 或跨用户访问已绑定会话 | 检查用户/会话映射 |
| `NOT_FOUND` | 404 | 文档 id 不存在 | — |
| `LOCK_EXIST` | 409 | 该会话已有进行中 run(重复提交),或有未处理断点却发 fresh | 等待前一请求返回;有断点则改发 resume |
| `PAUSE_EXPIRED` | 410 | 断点超 30min 未 resume,已清理 | 以新 `session_id` 重新 fresh |
| `SESSION_LIMIT` | 429 | 活跃会话数达上限 100 | 退避重试 |
| `GRAPH_TIMEOUT` | 504 | 单请求超 1800s 降级超时 | resume 场景可重试 resume(断点仍在);fresh 场景重新发起 |

非 `ApiError` 的未预期异常 → 裸 500。

## 3. 端点

### 3.1 POST /api/agent/run — 驱动一次执行(核心端点)

fresh(发起)与 resume(回填人工决策)共用本端点,按字段二态分派(`run.py:102`)。

**请求体 `RunRequest`:**

| 字段 | 类型 | 必选 | 说明 |
|---|---|---|---|
| `session_id` | string | 是 | 会话标识,调用方生成 |
| `document` | string | fresh 必选 | 待修订文档全文(纯文本/Markdown);resume 时忽略 |
| `query` | string \| null | 否 | 用户修订诉求(fresh 可空=纯分析);与 `human_response` 互斥,同给 → `PARAM_ERROR` |
| `human_response` | object \| null | resume 必选 | `{"action": string, "text": string}`;给了即判定为 resume |
| `biz_trace_id` | string \| null | 否 | 业务链路 id,原样回传,供 Java 侧关联日志 |

`human_response.action` 合法值取决于当前暂停节点(响应的 `node_id`):

| 暂停节点 | 合法 action | 语义 |
|---|---|---|
| `hitl1`(段落切分/论证树确认) | `skip` / `accept` / `edit` / `replay` | 跳过、接受、编辑(一期同 accept)、驳回重跑解析(有限次,最多 3 次) |
| `hitl2`(终稿确认,不可跳过的人工确认关卡) | `pass` / `decide` | `pass` 仅当无提议重写时合法(一键通过);`decide` 一期语义为全部驳回、原文逐字节保留 |

非法 action → `PARAM_ERROR`,断点保留,可换 action 重发。

**响应体 `RunResponse`(HTTP 200):**

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | `"NEED_HUMAN_INPUT"` \| `"SUCCESS"` \| `"FAILED"` | 本次请求的终止态 |
| `session_id` | string | 回显 |
| `trace_id` | string | 服务端生成的执行链路 id(同一 session 的多轮 resume 共用) |
| `node_id` | string \| null | 暂停节点(`hitl1` / `hitl2`);仅 NEED_HUMAN_INPUT |
| `human_question` | string \| null | 给人看的问题文案;仅 NEED_HUMAN_INPUT |
| `hint` | string \| null | 合法 action 提示文案;仅 NEED_HUMAN_INPUT |
| `detail` | object \| null | interrupt payload 全量序列化(形状见 §4);仅 NEED_HUMAN_INPUT |
| `final_document` | string \| null | 修订终稿全文;SUCCESS 必有,FAILED 可能有降级产出 |
| `errors` | string[] | 失败原因列表;仅 FAILED 非空 |
| `biz_trace_id` | string \| null | 回传 |

**示例 — fresh:**

```bash
curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H 'X-User-Id: java-svc' -H 'Content-Type: application/json' \
  -d '{"session_id":"s-42","query":"润色论证","document":"……全文……","biz_trace_id":"biz-001"}'
```

```json
{
  "status": "NEED_HUMAN_INPUT",
  "session_id": "s-42",
  "trace_id": "9be0…",
  "node_id": "hitl1",
  "human_question": "请确认段落切分是否合理。",
  "hint": "可回复 action：skip（跳过）/ accept（接受）/ edit（编辑，一期 ops 推后）/ replay（按 prompt 重跑）",
  "detail": { "argument_tree": [ … ], "paragraph_list": [ … ] },
  "final_document": null,
  "errors": [],
  "biz_trace_id": "biz-001"
}
```

**示例 — resume:**

```json
{"session_id": "s-42", "human_response": {"action": "accept", "text": ""}}
```

**并发语义:** 同一 `session_id` 同时只允许一个在跑 run(`session_locks` 行锁);HITL 暂停期锁保留,resume 复用。业务侧应对同一会话的请求串行化。

### 3.2 GET /api/agent/graph — 图拓扑(静态)

返回流水线节点/边视图,供进度 UI 渲染。响应 `GraphResponse`(`app.py:83`):

```json
{
  "nodes": [{"id": "hitl1", "label": "…", "type": "…", "color": null, "visible": true, "interrupt": true}, …],
  "edges": [{"source": "hitl1", "target": "parse+partition", "cond": "replay", "max": 3}, …],
  "warnings": []
}
```

节点 id 为不透明字符串(可含 `+`,如 `parse+partition`,禁止拆分)。
可见性受部署侧 `config/visibility.yaml` 影响(隐藏节点不出现在视图,执行照跑)。
本端点也可作就绪探针。

### 3.3 GET /api/agent/documents — 演示文档列表

列服务端 `markdown/` 下内置文档,供选择器。响应 `DocumentSummary[]`:

```json
[{"id": "paper_01_中文标题", "name": "1.某论文.md", "size": 12345, "preview": "# 标题"}]
```

### 3.4 GET /api/agent/documents/{doc_id} — 文档全文

响应 `DocumentContent`:`{"id", "name", "content"}`;未知 id → 404 `NOT_FOUND`。
注意:run 的 `document` 字段始终传**内容**而非 id——本端点只是取全文的便捷途径,业务侧自有文档可直接传文本。

### 3.5 GET /health — 健康检查

```json
{"db": "ok", "active_sessions": 1, "active_locks": 0, "ws_connections": 2}
```

`db` 为 `"ok"` / `"down"`。

### 3.6 GET /metrics — Prometheus 指标

`text/plain; version=0.0.4` 文本格式。

## 4. HITL `detail` 载荷形状

`detail` 是暂停节点 interrupt payload 的 `model_dump(mode="json")`,与 WS `human_pause` 事件同源一致。

### 4.1 hitl1 — `Hitl1Question`(`src/agents/hitl1/contract.py:174`)

```json
{
  "argument_tree": [
    {
      "argument_id": "a1",
      "argument_type": "…",
      "parent_id": null,
      "children_ids": ["a2"],
      "argument_weight": 60,
      "status": "unverified",
      "issue_tags": [],
      "candidate_hypotheses": [],
      "merge_decision": null,
      "adopted_hypothesis_id": null
    }
  ],
  "paragraph_list": [
    {
      "paragraph_id": "p1",
      "summary": "…",
      "original_content": "该段原文(字节级无损)",
      "argument_tree_ids": ["a1", "a2"]
    }
  ]
}
```

段落原文与切分取自 `paragraph_list`(段落聚合根单份持有原文);`Argument` 为纯推理结构,不含 `paragraph_id`/`content`,节点归属经 `paragraph_list[].argument_tree_ids` 反查。

### 4.2 hitl2 — `Hitl2Question`(`src/agents/hitl2/contract.py:151`)

```json
{
  "review": {
    "paragraphs": [
      {"paragraph_id": "p3", "original_text": "原文…", "proposed_text": "提议重写…"}
    ],
    "has_pending": true
  }
}
```

`has_pending=false`(无提议重写)时只有 `pass` 合法;`true` 时用 `decide`(一期=全驳回)。

## 5. WebSocket 实时事件流(可选)

```
WS /ws/agent/stream?session_id=<sid>    +  X-User-Id 头
```

只读尾随视图:建连首推 `graph_static`,再按 `event_seq` 回放该会话已落库事件到最新,然后 live 尾随。
断线重连自动补齐(事件 durable 落 `trace_events` 表);WS 连/断/慢都不影响 run。
同一 `session_id` 的新连接会顶掉旧连接。
归属校验失败(缺头/跨用户)→ close code 4001。

**消息 envelope**(每帧一条 JSON,`ws.py:222`):

```json
{"session_id": "s-42", "trace_id": "9be0…", "event_seq": 7, "event_type": "node_start", "payload": { … }}
```

`event_type` 词汇(`src/api_layer/trace_store.py:69`):

| event_type | 含义 |
|---|---|
| `graph_static` | 建连首帧,图拓扑(同 §3.2 形状);`trace_id=""`、`event_seq=-1` |
| `trace_start` | 一次执行链路开始 |
| `node_start` / `node_output` / `node_end` | 节点生命周期(payload 含 `node_id`、`label`、输入/输出摘要) |
| `llm_thinking` | LLM 流式 token(payload 含 `token`、`full_thought`);背压下可能合并 |
| `tool_call` | 工具调用(如检索) |
| `human_pause` | HITL 暂停(payload 含 `node_id`/`question`/`hint`/`detail`,与 HTTP 响应同源) |
| `stream_finish` | 执行正常收尾 |
| `stream_abort` | 异常中止(payload 含 `abort_reason`,如 `GRAPH_TIMEOUT`) |
| `heartbeat` | 心跳(30s 无数据帧时);`event_seq=-1`,客户端直接丢弃 |

单 trace 内 `event_seq` 从 0 单调递增,可据此去重/排序。

## 6. Java 对接建议

- **超时**:run 请求读超时设 ≥ 1830s;或业务侧限短超时 + 捕获 504 `GRAPH_TIMEOUT` 后按 §2.1 重试策略处理。
- **断点时限**:HITL 暂停 30min 内必须 resume,否则 `PAUSE_EXPIRED`(410),需以新会话重跑。若人工确认可能超时,业务侧应在 UI 层提示或自动代答(如 hitl1 `accept`)。
- **幂等/重试**:fresh 重复提交同一 `session_id` 会得 409 `LOCK_EXIST`,可安全用作幂等屏障;resume 超时后断点仍在,重发同一 resume 即可。
- **状态机**:业务侧只需依据 `status` × `node_id` 驱动,`hitl1`→`hitl2`→终态;`FAILED` 时读 `errors`,`final_document` 可能有原文降级产出。
- **不需要 WS 也能完成全流程**:HTTP 响应已含全部决策所需信息;WS 仅用于进度/思考流展示。
