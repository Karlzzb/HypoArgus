# HypoArgus V1 人才培养方案修订 API

| 字段 | 值                                                          |
|---|------------------------------------------------------------|
| 文档版本 | 1.1.0                                                      |
| 作者 | lzx                                                        |
| 创建日期 | 2026-07-20                                                 |
| 最后更新 | 2026-07-21                                                 |
| 文档状态 | 草稿                                                         |
| 接口基地址 | `http://127.0.0.1:8000`                                    |
| 依赖服务 | PostgreSQL、Redis、DashScope LLM、Volcano 搜索、Bisheng KB、Doris |
---

本文面向 Java 后端。服务默认由 `python -m api_layer.server` 启动，示例地址为
`http://127.0.0.1:8000`。旧 `/api/agent/*` 接口保持不变。

V8 修订（2026-07-21）：Result 接口轻量化，不再返回整篇原文；V1 业务自动穿透
HITL-2，Java/前端不感知；删除 `/review` 与 `/final-document` V1 路由。

## 1. 通用约定

- HTTP 前缀：`/api/v1/talent-program`
- WebSocket 前缀：`/ws/v1/talent-program`
- 所有接口均须传 `X-User-Id`。任务首次创建时绑定用户，跨用户读取返回 403。
- `job_id` 同时作为内部 LangGraph `thread_id/session_id`，但新接口不暴露内部命名。
- 时间字段为带时区 ISO-8601。
- 统一错误：`{"error":"ERROR_CODE","message":"可读说明"}`。
- 创建接口立即返回 202；后台自动通过 HITL-1 与 HITL-2，运行到 End 后进入 `COMPLETED`。

状态枚举与中文含义：

| 状态 | 含义 |
|---|---|
| `CREATED` | 已创建 |
| `RUNNING` | 分析中 |
| `RESULT_READY` | （兼容值）结果已生成；V1 业务流程不再用作终态 |
| `COMPLETED` | 三列结果已生成，可读取 `/result` |
| `FAILED` | 任务失败 |

V1 业务正常流转：`CREATED → RUNNING → COMPLETED`。`RESULT_READY` 作为 enum 值保留，
仅供旧 `/api/agent/*` 兼容；新 V1 接口不返回该状态。

## 2. 创建任务

`POST /api/v1/talent-program/revision-jobs`

请求为 `multipart/form-data`：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---:|---|
| `file` | PDF | 是 | 非空，最大 50 MiB |
| `scheme_name` | string | 是 | trim 后不可为空 |
| `major_name` | string | 是 | trim 后不可为空 |
| `enrollment_year` | integer | 是 | 1900～2200 |
| `employment_region` | string | 是 | trim 后不可为空 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/talent-program/revision-jobs \
  -H "X-User-Id: java-user-001" \
  -F "file=@scheme.pdf;type=application/pdf" \
  -F "scheme_name=2026版电气自动化技术专业人才培养方案" \
  -F "major_name=物联网应用技术" \
  -F "enrollment_year=2026" \
  -F "employment_region=天津"
```

成功为 `202 Accepted`：

```json
{"job_id":"job_9f7d6f41c28a","status":"CREATED"}
```

### 2.1 PDF/ZIP 解析说明

外部解析服务 `POST /api/parse`（由 `DOC_PARSE_BASE_URL` 配置）会返回：

- JSON（含 `markdown` / `content` / `text` / `data.markdown` 字段），或
- ZIP 二进制（MinerU 等服务返回的打包 `.md` + images + `middle.json`），或
- 纯文本 markdown。

Python 侧硬化逻辑：

1. 检测 `Content-Type` 为 JSON 时取顶层或嵌套 markdown 字段。
2. 非 JSON 时检查 `PK\x03\x04` 头与 `zipfile.is_zipfile()`，是则解压。
3. ZIP 内候选 `.md` 过滤 `__MACOSX/`、隐藏文件、`README`/`index` 等非正文。
4. 优先 `hybrid_auto/` 路径，无则取文件大小最大的 `.md`。
5. 提取后强校验：不得以 `PK` 开头、不得含 NUL 等异常二进制字符、不得为空。
6. 解析失败抛 `PDF_PARSE_FAILED`，不流入主图。

## 3. 查询任务状态

`GET /api/v1/talent-program/revision-jobs/{job_id}`

```bash
curl http://127.0.0.1:8000/api/v1/talent-program/revision-jobs/job_xxx \
  -H "X-User-Id: java-user-001"
```

```json
{
  "job_id": "job_xxx",
  "status": "RUNNING",
  "current_stage": "COMPLIANCE_CHECK",
  "progress": 60,
  "warning_count": 0,
  "error_count": 0,
  "created_at": "2026-07-20T19:04:05+08:00",
  "completed_at": null
}
```

四阶段及进度范围：

| code | 名称 | 范围 |
|---|---|---:|
| `DOCUMENT_PARSE` | 解析原文 | 0～20 |
| `STRUCTURE_ANALYSIS` | 拆分章节结构 | 20～35 |
| `COMPLIANCE_CHECK` | 合规性检测 | 35～90 |
| `FULL_DIAGNOSIS` | 全文诊断 | 90～100 |

状态、暂停点和重建数据来自 PostgreSQL side metadata、LangGraph Checkpoint 与 durable
trace，不写 Redis。进程重启后可据这些数据恢复 `COMPLETED` 任务。

## 4. WebSocket 业务事件

`WS /ws/v1/talent-program/revision-jobs/{job_id}`，握手头同样传 `X-User-Id`。

Java 建议在创建任务后立即连接；断线后以相同 URL 重连，服务会先回放 durable 事件，再接
live 事件。`event_seq` 在任务业务 trace 内单调递增，可用于去重。

```javascript
const ws = new WebSocket("ws://127.0.0.1:8000/ws/v1/talent-program/revision-jobs/job_xxx");
// 浏览器不能自定义 WS header，生产环境由 Java/Nginx 在握手时注入 X-User-Id。
ws.onmessage = event => console.log(JSON.parse(event.data));
```

Envelope：

```json
{
  "job_id": "job_xxx",
  "event_seq": 8,
  "event_type": "stage_progress",
  "timestamp": "2026-07-20T19:04:35+08:00",
  "payload": {
    "stage": {
      "code": "COMPLIANCE_CHECK",
      "name": "合规性检测",
      "index": 3,
      "total": 4,
      "status": "RUNNING"
    },
    "progress": 60,
    "code": "COMPLIANCE_PROGRESS",
    "message": "正在完成取证与证据裁决。"
  }
}
```

允许的事件只有：`job_started`、`stage_started`、`stage_progress`、`stage_completed`、
`log`、`job_warning`、`result_ready`、`job_completed`、`job_failed`、`heartbeat`。

V8 时序：`job_completed` 在 `result_ready` 之前发出 —— Python 先将任务标记 `COMPLETED`，
再发 `result_ready` 通知 Java 可以读取 `/result`。

不会暴露 prompt、SQL、LLM 思考、完整 State、Python 堆栈或内部工具调用。

WebSocket 鉴权失败以 4001 关闭。WS 只是 durable trace 的只读消费者，断开或慢客户端不会
取消、阻塞后台任务。

## 5. 获取诊断结果

`GET /api/v1/talent-program/revision-jobs/{job_id}/result`

仅 `COMPLETED` 可读，其他状态返回 `409 RESULT_NOT_READY`。响应包含页面所需三列数据：
左侧 `outline`、中部 `content_fragments`、右侧 `diagnoses` / `revisions` / `sources`。

### 5.1 响应示例

```json
{
  "job_id": "job_xxx",
  "status": "COMPLETED",
  "scheme": {
    "scheme_name": "2026版培养方案",
    "major_name": "物联网应用技术",
    "enrollment_year": 2026,
    "employment_region": "天津"
  },
  "diagnosed_at": "2026-07-21T10:36:40+08:00",
  "summary": {
    "diagnosis_count": 2,
    "pass_count": 1,
    "optimize_count": 0,
    "fix_count": 1,
    "revision_count": 1,
    "warning_count": 0
  },
  "outline": [
    {
      "section_id": "section_07_01",
      "parent_id": "section_07",
      "level": 2,
      "title": "（一）师资队伍",
      "order": 18,
      "paragraph_ids": ["p0032", "p0033"],
      "fragment_ids": ["fragment_001", "fragment_002"],
      "status": "FIX",
      "diagnosis_count": 2
    }
  ],
  "content_fragments": [
    {
      "fragment_id": "fragment_001",
      "section_id": "section_07_01",
      "paragraph_id": "p0032",
      "order": 32,
      "fragment_type": "PARAGRAPH",
      "original_excerpt": "本专业现有专兼职教师共29人，其中专任教师15人，兼职教师12人……",
      "proposed_text": "本专业现有专兼职教师共29人，其中专任教师15人、兼职教师12人，另有专业带头人2人……",
      "diagnosis_ids": ["diag_001", "diag_002"],
      "revision_id": "rev_001"
    },
    {
      "fragment_id": "fragment_002",
      "section_id": "section_07_01",
      "paragraph_id": "p0033",
      "order": 33,
      "fragment_type": "TABLE_ROWS",
      "original_excerpt": "| 类别 | 正高级 | 副高级 | 合计 |\n| 专任教师 | 1 | 4 | 15 |",
      "proposed_text": "| 类别 | 正高级 | 副高级 | 合计 |\n| 专任教师 | 1 | 4 | 15 |",
      "diagnosis_ids": ["diag_003"],
      "revision_id": "rev_002"
    }
  ],
  "diagnoses": [
    {
      "diagnosis_id": "diag_001",
      "section_id": "section_07_01",
      "paragraph_id": "p0032",
      "fragment_id": "fragment_001",
      "argument_id": "a_0032",
      "finding_type": "PROBLEM",
      "tag": {"code": "TEACHER_STRUCTURE", "name": "师资配置"},
      "status": "FIX",
      "status_name": "修改",
      "title": "教师数量统计不一致",
      "content": "正文中的专兼职教师人数与表格合计存在差异，需要统一统计口径。",
      "effective_verdict": "REFUTED",
      "confidence": 0.85,
      "source_ids": ["source_001"],
      "revision_id": "rev_001"
    }
  ],
  "revisions": [
    {
      "revision_id": "rev_001",
      "fragment_id": "fragment_001",
      "section_id": "section_07_01",
      "paragraph_id": "p0032",
      "action": "REPLACE",
      "target": "统一教师分类和数量统计口径。",
      "original_text": "本专业现有专兼职教师共29人……",
      "proposed_text": "本专业现有专兼职教师共29人，其中专任教师15人、兼职教师12人，另有专业带头人2人……",
      "reason": "正文人数与表格合计不一致。",
      "basis": "依据原表统计结果及相关专业教学标准进行修订。",
      "source_ids": ["source_001"]
    }
  ],
  "sources": [
    {
      "source_id": "source_001",
      "source_type": "WEB",
      "title": "职业教育专业教学标准",
      "url": "https://example.edu.cn/standard",
      "snippet": "专兼职教师比例应符合相关专业教学标准。",
      "file_id": null,
      "chunk_id": null,
      "summary": null,
      "structured_result": null
    }
  ]
}
```

### 5.2 ContentFragment DTO

```python
class ContentFragment(BaseModel):
    fragment_id: str
    section_id: str | None
    paragraph_id: str
    order: int
    fragment_type: FragmentType  # PARAGRAPH / TABLE_ROWS / LIST_ITEMS / HEADING / OTHER
    original_excerpt: str        # 来自真实 ParagraphRecord.original_content，可裁剪
    proposed_text: str | None    # 来自 rewrite_loop 的 proposed_rewrites[paragraph_id]
    diagnosis_ids: list[str]
    revision_id: str | None
```

`fragment_type` 枚举：

| 枚举值 | 说明 |
|---|---|
| `PARAGRAPH` | 普通段落 |
| `TABLE_ROWS` | Markdown 表格行 |
| `LIST_ITEMS` | 列表项 |
| `HEADING` | 章节标题 |
| `OTHER` | 其他（代码块等） |

### 5.3 原文片段规则

- 只生成与诊断或修订相关的片段：存在 `Diagnosis` 或 `Revision` 的段落才产 `ContentFragment`。
- `original_excerpt` 必须直接来自 `ParagraphRecord.original_content` 真实原文，可前后空白
  清理、长度裁剪，但不得由 LLM 概括或改写。
- 长度上限由 `HYPOARGUS_RESULT_FRAGMENT_MAX_CHARS` 配置（默认 2000）。
- `proposed_text` 来自 `proposed_rewrites[paragraph_id]`；无修订则为 `null`。
- `diagnosis_ids` 按段聚合所有指向该段的诊断 ID。
- `revision_id` 指向该段的修订建议；无修订则为 `null`。

### 5.4 Result 响应体大小限制

```text
HYPOARGUS_RESULT_MAX_BYTES=2097152   # 默认 2 MB
```

序列化完成后检查总字节数，超限抛 `ResultProjectionError`、任务进入 `FAILED`、不发
`result_ready`。正常目标为几十 KB 至几百 KB。

### 5.5 ID 关联一致性

```text
outline.fragment_ids       ⊆ content_fragments.fragment_id
diagnosis.fragment_id      ∈ content_fragments.fragment_id
revision.fragment_id      ∈ content_fragments.fragment_id
fragment.revision_id       ∈ revisions.revision_id
fragment.diagnosis_ids     ⊆ diagnoses.diagnosis_id
diagnosis.source_ids       ⊆ sources.source_id
revision.source_ids        ⊆ sources.source_id
```

数量恒等式：

```text
summary.diagnosis_count == diagnoses.length
summary.revision_count  == revisions.length
```

### 5.6 投影约定

- `SUPPORTED → PASS/STRENGTH`
- `REFUTED → FIX/PROBLEM`
- `CONFLICT → OPTIMIZE/OPTIMIZATION`
- `INCONCLUSIVE → OPTIMIZE/OPTIMIZATION`，内容明确写"证据不足，建议人工复核"
- 只使用 SearchAgent Evidence Judge 的 `effective_verdict` 与真实 `citation_ids`；不会再调用
  HypoArgus 事实 Judgment LLM，也不会制造无来源修订建议。

### 5.7 不再返回的内容

V8 删除的字段与路由：

- `document` 与 `document.blocks` 整字段删除；统一使用 `content_fragments`。
- `POST /api/v1/talent-program/revision-jobs/{job_id}/review` 删除。
- `GET /api/v1/talent-program/revision-jobs/{job_id}/final-document` 删除。
- `ReviewRequest` / `ReviewResponse` / `FinalDocumentResponse` / `ReviewOperation` /
  `ReviewAction` / `ReviewStatus` 等 DTO 删除。

自动生成的 `final_document` 只作内部图终态产物，不通过 V1 API 返回、不视为用户确认、
不覆盖业务原文。旧 `/api/agent/*` 的人工 HITL-2 行为不受影响。

### 5.8 投影完整性校验

投影完整性校验在任务发布结果前执行。原文、段落或裁决已存在但对应的 `content_fragments`
/`outline`/`diagnoses` 缺失，或 `content_fragments[].original_excerpt` 为空、以 `PK` 开头、
含 NUL 字符时，任务进入 `FAILED` 且不会发送 `result_ready`。Java 不会再收到状态正常的空壳
结果。

## 6. ~~提交 Review~~ （已删除）

V8 起 V1 业务 API 不再提供 `/review` 与 `/final-document`。HITL-2 由 V1 Job Runner 自动
穿透：

```text
rewrite_loop → result_project → hitl2 → 自动构造真实 ConfirmRewriteOp 并 Resume → End
```

- `result_project` 必须先完成并将三列结果写入 record。
- 图到达 End 后再将任务状态设为 `COMPLETED` 并发送 `result_ready`。
- 自动生成的 `final_document` 留在 LangGraph checkpoint 作为图终态产物，不对外返回。
- 旧 `/api/agent/*` 的人工 HITL-2 行为保持不变。

## 7. Structured Redis 快照

Redis **只**保存 Structured Query 的完整 SCALAR/LIST/TABLE 快照；job、WS 事件、诊断、修订、
终稿均不写 Redis。Java 不需要调用 Python 分页接口，直接按 ID 读取 Redis。

环境变量定义见 [.env.example](../.env.example)：

```text
HYPOARGUS_REDIS_HOST
HYPOARGUS_REDIS_PORT=6379
HYPOARGUS_REDIS_PASSWORD
HYPOARGUS_REDIS_DB=2
HYPOARGUS_REDIS_TIMEOUT_MS=10000
HYPOARGUS_REDIS_SSL=false
HYPOARGUS_STRUCTURED_REDIS_PREFIX=hypoargus:structured
HYPOARGUS_STRUCTURED_RESULT_TTL_SECONDS=604800
HYPOARGUS_STRUCTURED_PAGE_SIZE=100
```

`TIMEOUT_MS` 会转换成 redis-py 所需的秒。Client 在 SearchAgent worker event loop 内懒创建并
复用连接池，随 SearchAgent dependencies 关闭；不会跨 event loop 复用锁或连接。

Key：

```text
hypoargus:structured:{structured_result_id}:meta
hypoargus:structured:{structured_result_id}:page:{page}
```

meta 示例：

```json
{
  "structured_result_id":"sr_xxx",
  "data_type":"TABLE",
  "row_count":201,
  "column_count":3,
  "columns":["major_name","employment_count","rate"],
  "page_size":100,
  "page_count":3,
  "value":null,
  "unit":null
}
```

page 示例：

```json
{"page":1,"page_size":100,"total_rows":201,"rows":[{}]}
```

SCALAR 值写在 meta 的 `value`，无 page；LIST/TABLE 写分页。所有 key 使用同一 TTL。写入通过
transaction pipeline 完成，部分失败会清理 key；快照失败时 Structured candidate 变为不可用，
最终结果不会返回悬空 ID。

Java Jedis 示例：

```java
String prefix = "hypoargus:structured:" + structuredResultId;
String metaJson = jedis.get(prefix + ":meta");
String firstPageJson = jedis.get(prefix + ":page:1");
```

结果中的轻量引用：

```json
{
  "source_type":"STRUCTURED",
  "snippet":"记录1：专业=物联网应用技术；就业率=95%。",
  "structured_result":{
    "structured_result_id":"sr_xxx",
    "data_type":"TABLE",
    "row_count":201,
    "column_count":3,
    "page_size":100,
    "page_count":3
  }
}
```

## 8. 错误码

| 错误码 | HTTP |
|---|---:|
| `PARAM_ERROR` / `UNSUPPORTED_FILE_TYPE` / `FILE_EMPTY` | 400 |
| `FILE_TOO_LARGE` | 413 |
| `FORBIDDEN` | 403 |
| `JOB_NOT_FOUND` | 404 |
| `PDF_PARSE_FAILED` | 422 |
| `RESULT_NOT_READY` | 409 |
| `STRUCTURED_SNAPSHOT_FAILED` / `JOB_FAILED` / `INTERNAL_ERROR` | 500 |

V8 删除的错误码：`REVIEW_NOT_READY` / `REVIEW_ALREADY_SUBMITTED` / `REVIEW_INCOMPLETE`。

## 9. 完整成功时序

1. Java multipart 创建 job，收到 202。
2. Java 建立 WS；Python 解析 PDF（ZIP 自动解压取 markdown）、自动 ACCEPT HITL-1。
3. Web、KB、Structured 与 SearchAgent Evidence Judge 执行；Structured 全量结果先写 Redis。
4. Python 完成 Merge、Impact、Consistency、rewrite_loop，state 含 `proposed_rewrites`。
5. Python 在 hitl2 pause 时**先投影 Result**（`result_project`），写入 `record.result`，
   校验完整性、校验响应体大小；任何一项失败进入 `FAILED`。
6. Python 自动构造 `Hitl2Reply(DECIDE, ops=[ConfirmRewriteOp(pid) for pid in proposed_rewrites])`，
   resume 图到 End；`final_document` 留在 checkpoint、不对外返回。
7. 任务状态变为 `COMPLETED`、发 `job_completed`。
8. Python 发 `result_ready`（在 `job_completed` 之后）。
9. Java GET `/result`，获取 `outline` + `content_fragments` + `diagnoses` + `revisions` +
   `sources`，渲染三列页面。

## 10. Java 页面字段映射

| 页面区域 | Result 字段 |
|---|---|
| 左侧目录 | `outline`（含 `fragment_ids` 用于筛选中部片段） |
| 中部原文片段与建议修改 | `content_fragments` |
| 右侧诊断结论 | `diagnoses`（`fragment_id` 关联到中部片段） |
| 右侧修订建议与依据 | `revisions`（`fragment_id` 关联到中部片段） |
| 支撑来源 | `sources` |

前端点击章节后按 `section_id` 或 `outline.fragment_ids` 筛选 `content_fragments`。章节无
问题片段时中部显示"该章节暂未发现需要修订的内容"。
