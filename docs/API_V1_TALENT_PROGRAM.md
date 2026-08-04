> 文档版本：2.5.0  
> 最后更新：2026-08-04  
> 文档负责：Lzx  
> 接口地址：`http://127.0.0.1:8000`

本文档描述后端需要对接的三种修订入口：

- 全文修订；
- 单段落证据修订；
- 用户划词/批注意见重写。

全文修订和单段落证据修订是异步任务，共用任务状态、WebSocket 和结果接口；用户划词或全文直接重写是无状态 SSE 接口，流式返回重写文本，不创建 `job_id`。

## 1. 通用约定

### 1.1 接口前缀

```text
HTTP      /api/v1/talent-program
WebSocket /ws/v1/talent-program
```

### 1.2 用户身份

所有 HTTP 请求和 WebSocket 握手都必须携带：

```http
X-User-Id: <用户唯一 ID>
```

任务与创建用户绑定。创建任务、查询状态、读取结果和连接 WebSocket 时必须使用同一个 `X-User-Id`，否则返回 `403 FORBIDDEN`；WebSocket 鉴权失败时关闭码为 `4001`。

### 1.3 异步任务模型

全文修订和单段落证据修订采用相同的异步调用方式：

```text
1. 调用创建接口
2. 获得 job_id
3. 使用 job_id 连接 WebSocket 或轮询任务状态
4. 状态变为 RESULT_READY
5. 调用统一结果接口读取完整结果
```

两个创建接口只返回：

```json
{
  "job_id": "job_9a5fb2cb7a6243e9871533f3f62167a2",
  "status": "CREATED"
}
```

完整修订结果不会由创建接口直接返回。

### 1.4 任务状态

- `CREATED`：任务已经创建，等待后台执行。
- `RUNNING`：任务正在执行。
- `RESULT_READY`：HypoArgus 已生成完整结果，可以调用结果接口。
- `COMPLETED`：预留的业务完成状态。
- `FAILED`：任务执行失败。

当前服务正常完成后停留在 `RESULT_READY`，不会自动变为 `COMPLETED`。

正常流程：

```text
CREATED → RUNNING → RESULT_READY
```

异常流程：

```text
CREATED/RUNNING → FAILED
```

### 1.5 任务类型与动态业务阶段

两种异步任务共用 WebSocket 协议。调用方不得写死阶段数量，应以 `job_started.payload.workflow.stages` 为准动态渲染。

任务类型：

- `FULL_DOCUMENT_REVISION`：全文修订。
- `SINGLE_PARAGRAPH_REVISION`：单段落证据修订。

全文修订使用 10 个用户可理解阶段：

1. `DOCUMENT_PARSE`：解析文档。
2. `CHAPTER_RECOGNITION`：识别章节结构。
3. `SOURCE_LOCATION_CHECK`：校对分析结果与原文位置。
4. `CONTENT_SEGMENTATION`：拆分文档内容。
5. `CONTENT_ALIGNMENT`：对齐章节、段落和论点结构。
6. `STRUCTURE_VALIDATION`：检查结构质量，必要时内部重新拆分或对齐。
7. `CLAIM_EXTRACTION`：提取待核验内容。
8. `SOURCE_RETRIEVAL`：检索公开资料、知识库和结构化数据。
9. `EVIDENCE_AND_REWRITE`：核验证据并生成修订建议。
10. `RESULT_VALIDATION`：校验并整理结果。

单段落修订不执行全文解析和切分，使用 6 个阶段：

1. `PARAGRAPH_LOAD`：读取所选段落。
2. `CLAIM_EXTRACTION`：提取待核验内容。
3. `SOURCE_RETRIEVAL`：检索相关资料。
4. `EVIDENCE_JUDGMENT`：核验证据。
5. `PARAGRAPH_REWRITE`：生成修订建议。
6. `RESULT_VALIDATION`：校验并整理结果。

后端会保持阶段序号和整体进度单调递增。内部重试不会让用户阶段倒退，而会通过 `stage_progress` 活动消息说明“正在重新处理”。

### 1.6 时间与空值

- 时间使用 ISO 8601 格式，例如 `2026-07-26T08:30:00+00:00`。
- 可空字段使用 JSON `null`。
- 无数据的列表返回 `[]`，不返回 `null`。
- `progress` 的取值范围为 `0`～`100`。

### 1.7 统一错误响应

所有 HTTP 错误统一返回：

```json
{
  "error": "PARAM_ERROR",
  "message": "请求参数不完整或格式错误"
}
```

常见错误：

- `400 PARAM_ERROR`：参数缺失、格式错误或互斥参数同时提交。
- `400 UNSUPPORTED_FILE_TYPE`：文件类型不支持，或将二进制内容传入 `text`。
- `403 FORBIDDEN`：缺少 `X-User-Id`，或无权访问该任务。
- `404 JOB_NOT_FOUND`：任务不存在。
- `409 RESULT_NOT_READY`：任务结果尚未生成。
- `413 FILE_TOO_LARGE`：上传文件超过 50 MB。
- `500 JOB_FAILED`：后台任务执行失败。
- `500 INTERNAL_ERROR`：服务内部错误。

后台运行失败不会重新改变创建接口已经返回的 HTTP `202`。调用方应通过状态接口或 WebSocket 的 `job_failed` 事件获知失败。

## 2. WebSocket

WebSocket 用于接收全文和单段落两种异步任务的实时状态。连接建立后会先回放该任务已经持久化的历史事件，再继续推送新事件。用户划词接口不使用 WebSocket。

```text
WS /ws/v1/talent-program/revision-jobs/{job_id}
```

### 请求

请求头：

```http
X-User-Id: <创建任务时使用的用户 ID>
```

路径参数：

| 参数 | 类型 | 必填 | 说明 |
|---|---|:---:|---|
| `job_id` | string | 是 | 任一创建接口返回的任务 ID |

### 返回

每条消息都使用以下结构：

```json
{
  "job_id": "job_9a5fb2cb7a6243e9871533f3f62167a2",
  "event_seq": 7,
  "event_type": "stage_progress",
  "timestamp": "2026-07-27T08:31:20.125000+00:00",
  "payload": {
    "stage": {
      "code": "SOURCE_RETRIEVAL",
      "name": "检索相关资料",
      "index": 8,
      "total": 10,
      "status": "RUNNING"
    },
    "progress": 62,
    "progress_mode": "DETERMINATE",
    "code": "SOURCE_RETRIEVAL_STARTED",
    "message": "正在检索公开资料、知识库和结构化数据。"
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `job_id` | string | 任务 ID |
| `event_seq` | integer | 任务事件序号，用于排序和去重；心跳事件固定为 `-1` |
| `event_type` | string | 事件类型 |
| `timestamp` | string(date-time) | 事件产生时间 |
| `payload` | object | 当前事件的数据 |

`job_started` 会下发任务类型和该任务实际采用的动态阶段列表。全文示例：

```json
{
  "event_type": "job_started",
  "payload": {
    "progress": 0,
    "job_type": "FULL_DOCUMENT_REVISION",
    "workflow": {
      "code": "FULL_DOCUMENT_REVISION_V2",
      "version": "2.0",
      "total": 10,
      "stages": [
        {
          "code": "DOCUMENT_PARSE",
          "name": "解析文档",
          "index": 1,
          "start_progress": 0,
          "end_progress": 8
        },
        {
          "code": "CHAPTER_RECOGNITION",
          "name": "识别章节结构",
          "index": 2,
          "start_progress": 8,
          "end_progress": 16
        }
      ]
    }
  }
}
```

`workflow.stages` 示例只截取前两项，实际全文任务返回 10 项，单段落任务返回 6 项。前端应使用该数组渲染步骤，不应根据任务类型自行写死步骤。

当阶段内的 LLM、文档切分或 SearchAgent 长时间运行而暂时没有可计算进度时，后端仍复用 `stage_progress` 推送活动消息：

```json
{
  "event_type": "stage_progress",
  "payload": {
    "stage": {
      "code": "SOURCE_RETRIEVAL",
      "name": "检索相关资料",
      "index": 8,
      "total": 10,
      "status": "RUNNING"
    },
    "progress": 62,
    "progress_mode": "INDETERMINATE",
    "activity": true,
    "code": "STAGE_STILL_RUNNING",
    "message": "多个资料源正在并行检索。",
    "elapsed_seconds": 31
  }
}
```

活动消息不会虚构或提高进度值。默认在连续约 10 秒没有其他业务事件时发送一次；可通过环境变量 `HYPOARGUS_WS_ACTIVITY_INTERVAL_SECONDS` 调整，最小值为 5 秒。底层 `heartbeat` 仅维持连接，不应展示为业务日志。

事件类型：

- `job_started`：后台任务开始，并携带 `job_type` 与完整 `workflow` 阶段定义。
- `stage_started`：业务阶段开始。
- `stage_progress`：业务阶段进度或阶段内活动更新；`activity=true` 时不代表进度增加。
- `stage_completed`：业务阶段完成。
- `log`：普通业务日志。
- `job_warning`：非致命警告。
- `result_ready`：结果已经生成，可以调用结果接口。
- `job_completed`：业务任务完全结束；当前版本一般不会产生。
- `job_failed`：任务失败。
- `heartbeat`：连接空闲期间的心跳，`payload` 为 `{}`。

`result_ready` 的 `payload` 示例：

```json
{
  "progress": 100,
  "paragraph_count": 40,
  "diagnosis_count": 40,
  "pass_diagnosis_count": 16,
  "actionable_diagnosis_count": 24,
  "affected_paragraph_count": 24,
  "revision_count": 20
}
```

`job_failed` 的 `payload` 示例：

```json
{
  "error": "JOB_FAILED",
  "message": "任务执行失败"
}
```

调用方收到 `result_ready` 后应调用结果接口，并可以主动关闭 WebSocket。当前服务不会因为进入 `RESULT_READY` 而主动断开连接；连接保持期间仍可能收到 `heartbeat`。

断线重连时，同一个 `job_id` 会回放历史业务事件。调用方应使用 `event_seq` 去重；`heartbeat` 不参与业务事件排序。

### 2.1 各类页面如何复用同一套 WebSocket

全文修订弹框和单段落右侧“AI 分析过程”复用同一个 WebSocket 地址、事件包结构和断线回放机制，但展示方式可以不同：

- 全文弹框：使用 `job_started.payload.workflow.stages` 渲染 10 个动态步骤，并展示整体进度与最近业务日志。
- 单段落面板：使用同一事件流中的当前 `stage`、`message` 和少量 `metrics` 展示当前活动；可以不渲染完整 6 步步骤条。
- 各类页面都不得写死阶段数量或阶段名称。
- `log` 与 `stage_progress.message` 是经过业务化转换的执行信息，不是模型私有推理过程。前端标题建议使用“AI 分析过程”或“AI 处理进度”。

同一 `job_id` 如果被多个组件同时展示，建议前端按 `job_id` 只维护一个 WebSocket 连接，并通过统一状态仓库向多个组件分发，避免重复建立连接和重复回放事件。全文任务与单段落任务通常拥有不同的 `job_id`，应分别连接。

### 2.2 前端推荐状态机

前端应按以下规则处理事件：

1. 收到 `job_started`：保存 `job_type`、`workflow.code` 和完整 `workflow.stages`。
2. 收到 `stage_started`：将对应阶段标记为 `RUNNING`，并更新当前阶段。
3. 收到 `stage_progress`：更新当前活动文案；只有 `progress_mode=DETERMINATE` 时才将其解释为可计算进度。
4. 收到 `stage_completed`：将对应阶段标记为 `COMPLETED`。
5. 收到 `job_warning`：展示非致命提示，但继续等待结果。
6. 收到 `job_failed`：停止等待并展示失败状态。
7. 收到 `result_ready`：调用结果接口，成功取得结果后主动关闭 WebSocket。
8. 收到 `heartbeat`：只维持连接，不写入用户日志、不更新步骤和进度。

每个客户端都应保存已处理的最大 `event_seq`。对 `event_seq <= last_event_seq` 的业务事件直接忽略；`heartbeat.event_seq=-1` 不参与去重。

### 2.3 用户可见消息与内部调试信息

业务 WebSocket 只保证以下字段稳定：

- `stage`、`progress`、`progress_mode`；
- `code`、`message`、`activity`、`elapsed_seconds`；
- 与页面展示直接相关的少量汇总 `metrics`。

内部 LangGraph 节点名、Prompt、工具调用参数、完整检索诊断和大体量调试指标不属于前端契约，可能只写入服务日志或 Langfuse。调用方不得依赖未在本文档中声明的内部指标字段。

### 2.4 阶段重试与自动桥接

全文结构分析可能在内部执行多轮“拆分—对齐—检查”。用户阶段不会倒退，后端会将内部循环聚合为活动消息，例如“检测到部分内容需要调整，正在优化拆分和关联结果”。

部分 LangGraph 子图只能向外暴露外层节点。若后端已观察到更后面的阶段开始，说明中间步骤已经完成，服务可能补发带 `auto_bridged=true` 的紧凑 `stage_started`/`stage_completed` 事件，确保动态步骤列表不存在空洞。前端按普通阶段事件处理即可。

## 3. 创建全文修订任务

该接口用于提交完整培养方案。请求可以上传 PDF/DOCX 文件，也可以直接传入 Markdown/纯文本。正常调用时选择一种；如果调试工具在上传文件时仍附带了未勾选的旧 `text` 值，服务端以 `file` 为准并忽略 `text`。文件会调用 MinerU 转换，文本会直接进入切分流程。

```http
POST /api/v1/talent-program/revision-jobs
Content-Type: multipart/form-data
```

### 入参

请求头：

```http
X-User-Id: <用户唯一 ID>
```

表单字段：

| 字段 | 类型 | 必填 | 说明 |
|---|---|:---:|---|
| `file` | file | 条件必填 | PDF 或 DOCX 文件，最大 50 MB；存在有效文件时优先使用 |
| `text` | string | 条件必填 | Markdown 或纯文本；未上传文件时使用 |
| `scheme_name` | string | 是 | 培养方案名称 |
| `major_name` | string | 是 | 专业名称 |
| `enrollment_year` | integer | 是 | 入学年份，范围 `1900`～`2200` |
| `employment_region` | string | 是 | 就业目标区域 |

约束：

```text
file 有值时：text 必须为空
text 有值时：file 必须为空
```

文件方式示例：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/talent-program/revision-jobs" \
  -H "X-User-Id: user-001" \
  -F "file=@培养方案.pdf" \
  -F "scheme_name=2026版人才培养方案" \
  -F "major_name=软件工程" \
  -F "enrollment_year=2026" \
  -F "employment_region=全国"
```

文本方式示例：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/talent-program/revision-jobs" \
  -H "X-User-Id: user-001" \
  -F "text=# 软件工程专业人才培养方案" \
  -F "scheme_name=2026版人才培养方案" \
  -F "major_name=软件工程" \
  -F "enrollment_year=2026" \
  -F "employment_region=全国"
```

### 返回

成功时返回 HTTP `202 Accepted`：

```json
{
  "job_id": "job_9a5fb2cb7a6243e9871533f3f62167a2",
  "status": "CREATED"
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `job_id` | string | 后续连接 WebSocket、查询状态和读取结果时使用的任务 ID |
| `status` | string | 创建时通常为 `CREATED` |

使用 `file` 创建任务时，MinerU 返回的任务 ID 最终位于结果的 `scheme.task_id`；使用 `text` 创建任务时该字段为 `null`。

## 4. 创建单段落修订任务

该接口用于修订一个已经完成切分的段落。接口不会再次执行全文解析或切分，但会进入与全文任务共享的 ReAct SearchAgent、证据判断、重写和质量校验链路。

```http
POST /api/v1/talent-program/paragraph-revisions
Content-Type: multipart/form-data
```

### 入参

请求头：

```http
X-User-Id: <用户唯一 ID>
```

表单字段：

| 字段 | 类型 | 必填 | 说明 |
|---|---|:---:|---|
| `paragraph_id` | string | 是 | 段落唯一 ID |
| `paragraph_text` | string | 是 | 待修订的完整段落原文 |
| `document_id` | string | 否 | 文档 ID，默认 `single-paragraph` |
| `request_id` | string | 否 | 兼容保留字段；不作为任务主键，后续操作必须使用响应中的 `job_id` |
| `original_items` | string(JSON) | 否 | 原文论据数组；不传时由服务自动提取 |
| `scheme_name` | string | 条件必填 | 方案名称；方案字段必须全部传入或全部不传 |
| `major_name` | string | 条件必填 | 专业名称；方案字段必须全部传入或全部不传 |
| `enrollment_year` | integer | 条件必填 | 入学年份，范围 `1900`～`2200` |
| `employment_region` | string | 条件必填 | 就业区域；方案字段必须全部传入或全部不传 |
| `keep_original_if_no_issue` | boolean | 否 | 无问题时是否保留原文，默认 `false` |

`original_items` 是 multipart 中的普通文本字段，其内容必须是 JSON 数组字符串。每个数组项：

- 使用 `item_id` 或 `evidence_id` 表示论据 ID，至少提供一个；
- `content` 为必填的论据文本；
- `source_anchor` 为可选的原文定位文本。

示例值：

```json
[
  {
    "evidence_id": "e-p-001-1",
    "content": "实践教学学时占总学时的38%",
    "source_anchor": "实践教学学时占比38%"
  }
]
```

完整请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/talent-program/paragraph-revisions" \
  -H "X-User-Id: user-001" \
  -F "document_id=doc-001" \
  -F "paragraph_id=p-001" \
  -F "paragraph_text=实践教学学时占总学时的38%，重点培养学生的工程实践能力。" \
  -F 'original_items=[{"evidence_id":"e-p-001-1","content":"实践教学学时占总学时的38%","source_anchor":"实践教学学时占比38%"}]' \
  -F "scheme_name=2026版人才培养方案" \
  -F "major_name=软件工程" \
  -F "enrollment_year=2026" \
  -F "employment_region=全国"
```

如果不传 `original_items`，服务先从 `paragraph_text` 中提取论据，再继续检索和重写。方案字段全部不传时，结果中的方案信息使用服务默认值；单段落不调用 MinerU，因此 `scheme.task_id` 始终为 `null`。

### 返回

成功时返回 HTTP `202 Accepted`，结构与全文创建接口完全一致：

```json
{
  "job_id": "job_815082917bcb4dcfb0c79bd0b1806ccd",
  "status": "CREATED"
}
```

后续统一使用：

```text
状态      GET /api/v1/talent-program/revision-jobs/{job_id}
结果      GET /api/v1/talent-program/revision-jobs/{job_id}/result
WebSocket /ws/v1/talent-program/revision-jobs/{job_id}
```

## 5. 用户划词或全文直接重写

该接口用于修改页面中尚未保存的内容，支持单段划词、多个段落以及全文直接重写。调用方在一次 POST 请求中提交原文和用户意见，服务端通过 SSE 持续返回运行阶段、心跳、文本增量、段落结果和最终汇总。

该接口只进入重写节点的 `USER_INSTRUCTION` 分支，不进入 Hypothesis、ReAct SearchAgent、Evidence Judge 或普通 Rewrite Gate。它不创建任务、不返回 `job_id`、不连接任务 WebSocket，也不使用任务状态和结果接口。

```http
POST /api/v1/talent-program/selection-revisions
Content-Type: application/json
Accept: text/event-stream
```

### 请求

请求头：

```http
X-User-Id: <用户唯一 ID>
Content-Type: application/json
Accept: text/event-stream
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|:---:|---|
| `action` | string | 否 | 当前只支持 `revise`，省略时默认为 `revise` |
| `comment` | string | 是 | 用户本轮改写意见，长度 1～2000 |
| `feedback` | array | 是 | 至少包含一个待重写段落 |
| `feedback[].paragraph_id` | string | 是 | 页面当前使用的段落 ID，用于关联 SSE 事件和最终结果 |
| `feedback[].paragraph_text` | string | 是 | 页面中尚未保存的完整段落原文 |
| `feedback[].quote` | string[] | 否 | 用户划选的原文片段；空数组或省略表示对完整段落提出意见 |

单段划词示例：

```json
{
  "action": "revise",
  "comment": "整体口吻克制些，并压缩重复表达",
  "feedback": [
    {
      "paragraph_id": "p-001",
      "paragraph_text": "本段当前尚未保存的完整原文……",
      "quote": [
        "产教融合的课程实施路径",
        "校企双主体育人机制"
      ]
    }
  ]
}
```

全文重写示例：

```json
{
  "action": "revise",
  "comment": "全文口吻更加克制，压缩重复表达并改善段落衔接",
  "feedback": [
    {
      "paragraph_id": "p-001",
      "paragraph_text": "第一段完整原文……",
      "quote": []
    },
    {
      "paragraph_id": "p-002",
      "paragraph_text": "第二段完整原文……",
      "quote": []
    },
    {
      "paragraph_id": "p-003",
      "paragraph_text": "第三段完整原文……",
      "quote": []
    }
  ]
}
```

全文必须按页面已有段落拆成多个 `feedback[]` 项。不要将整篇文档拼成一个超长
`paragraph_text`，否则模型上下文、Markdown 结构保护和结果定位都无法稳定保证。

请求规则：

- 每条 `quote` 必须能在对应 `paragraph_text` 中找到；
- `quote` 为空时按用户意见重写完整段落；
- 同一 `paragraph_id` 重复出现时会合并划词，但其 `paragraph_text` 必须一致；
- `quote` 只用于定位重点，不把修改范围限制在选中文字内部；
- 每个 `paragraph_ready.revision.proposed_text` 都是可直接替换的完整段落；
- 不检索外部证据，不新增外部事实、Citation、政策、机构或数字；
- `comment` 同时包含文字修改和“是否正确、对不对、核实”等事实核验请求时，
  接口只执行可安全完成的文字修改，原样保留相关数字、代码、专名和事实值；
- 如需判断专业代码、政策、数据等事实是否正确，应改用单段落修订或全文修订接口，
  由 ReAct SearchAgent 完成检索与裁决；
- 模型空输出、原样返回或质量不合格时自动重试并尝试事实封闭兜底；
- 如果模型和事实封闭兜底仍无法形成可安全采用的实质变化，接口保持 `200 SUCCESS`，
  在 `proposed_text` 中返回可展示的原段落并标记 `fallback_used=true`，不会因
  `NO_OP_REWRITE` 返回 500。

### SSE 通用格式

请求校验通过后返回 HTTP `200 OK`，响应类型为 `text/event-stream`。每个事件包含递增的 `id`、事件名称 `event` 和单行 JSON `data`：

```text
id: 1
event: started
data: {"request_id":"selection_xxx","status":"RUNNING","total_paragraphs":2}

id: 2
event: progress
data: {"request_id":"selection_xxx","stage":"REWRITING","completed_paragraphs":0,"total_paragraphs":2}
```

`request_id` 只用于关联本次 SSE 连接中的事件，不是 `job_id`，不会落库，也不能用于任务状态、任务结果或 WebSocket 接口。

### SSE 事件

事件顺序为：

```text
started
→ progress(REWRITING)
→ heartbeat（生成时间较长时，可重复）
→ content_delta（每个段落可重复）
→ paragraph_ready
→ progress(QUALITY_VALIDATED)
→ completed
```

| 事件 | 说明 |
|---|---|
| `started` | 请求已接收，返回临时 `request_id` 和段落总数 |
| `progress` | 可审计的处理阶段和已完成段落数，不包含模型内部隐式推理 |
| `heartbeat` | 长时间生成期间每 10 秒发送一次，防止代理断开 |
| `content_delta` | 已完成质量处理的段落文本增量，用于打字机展示 |
| `paragraph_ready` | 单个段落的稳定完整结果，可直接更新页面 |
| `completed` | 全部完成；其中的 `revision_count/revisions/warnings` 是最终结果 |

`started`：

```json
{
  "request_id": "selection_7cdd...",
  "status": "RUNNING",
  "total_paragraphs": 3,
  "message": "已接收用户改写请求。"
}
```

`progress`：

```json
{
  "request_id": "selection_7cdd...",
  "stage": "REWRITING",
  "completed_paragraphs": 0,
  "total_paragraphs": 3,
  "message": "正在按用户意见重写并进行质量校验。"
}
```

`stage` 当前取值：

- `REWRITING`：正在执行用户指令重写和质量处理；
- `QUALITY_VALIDATED`：一个段落已经形成稳定结果。

`heartbeat`：

```json
{
  "request_id": "selection_7cdd...",
  "timestamp": "2026-07-28T07:06:56.225706+00:00",
  "completed_paragraphs": 0,
  "total_paragraphs": 3
}
```

`content_delta`：

```json
{
  "request_id": "selection_7cdd...",
  "paragraph_id": "p-001",
  "order": 0,
  "delta_index": 1,
  "delta": "本专业名称表述为“计算机应用技术”……"
}
```

同一段落可能收到多条 `content_delta`。调用方应按 `paragraph_id` 分组，再按从 1 开始的 `delta_index` 顺序拼接 `delta`。`order` 从 0 开始，表示该段在本次请求中的原始顺序。

`content_delta` 是质量处理后的文本分块，不是模型原始 Token，也不包含模型内部 Chain of Thought。稳定落库内容必须以 `paragraph_ready` 或 `completed` 为准。

`paragraph_ready`：

```json
{
  "request_id": "selection_7cdd...",
  "order": 0,
  "revision": {
    "paragraph_id": "p-001",
    "quote": ["产教融合的课程实施路径"],
    "rewrite_type": "USER_INSTRUCTION",
    "action": "REPLACE",
    "original_text": "本段当前尚未保存的完整原文……",
    "proposed_text": "按用户意见生成的完整替换段落……",
    "reason": "用户指令：整体口吻克制些，并压缩重复表达",
    "basis": "USER_INSTRUCTION_NO_EXTERNAL_FACT",
    "source_ids": [],
    "fallback_used": false
  }
}
```

`revision` 字段说明：

| 字段 | 类型 | 说明 |
|---|---|---|
| `paragraph_id` | string | 与请求中的段落 ID 对应 |
| `quote` | string[] | 请求中用于定位的划词片段 |
| `rewrite_type` | string | 固定为 `USER_INSTRUCTION` |
| `action` | string | 固定为 `REPLACE` |
| `original_text` | string | 原始完整段落 |
| `proposed_text` | string | 可直接替换的完整段落结果 |
| `reason` | string | 本次用户改写指令或安全兜底原因 |
| `basis` | string | 固定为 `USER_INSTRUCTION_NO_EXTERNAL_FACT` |
| `source_ids` | string[] | 固定为空数组，因为本接口不执行 Search |
| `fallback_used` | boolean | `false` 表示采用通过质量处理的模型结果；`true` 表示采用确定性编辑或原文显示兜底 |

`completed`：

```text
event: completed
data: {
  "request_id": "selection_xxx",
  "status": "SUCCESS",
  "revision_count": 1,
  "revisions": [
    {
      "paragraph_id": "p-001",
      "quote": ["产教融合的课程实施路径"],
      "rewrite_type": "USER_INSTRUCTION",
      "action": "REPLACE",
      "original_text": "本段当前尚未保存的完整原文……",
      "proposed_text": "按用户意见生成的完整替换段落……",
      "reason": "用户指令：整体口吻克制些，并压缩重复表达",
      "basis": "USER_INSTRUCTION_NO_EXTERNAL_FACT",
      "source_ids": [],
      "fallback_used": false
    }
  ],
  "warnings": []
}
```

`completed.revisions` 按请求中的段落顺序排列，是本次调用的最终完整结果。收到
`completed` 后服务端正常关闭 SSE 连接。

### 调用端处理规则

- 该接口是 POST SSE。浏览器原生 `EventSource` 不能发送 POST JSON，应使用
  `fetch` 的流式读取能力；Java 服务端可使用 WebClient、OkHttp 或其他支持 SSE 的客户端；
- Nginx 或网关必须关闭该路由的响应缓冲，否则事件可能在请求结束时一次性到达；
- 收到 `content_delta` 可做实时展示，收到 `paragraph_ready` 后用完整
  `proposed_text` 覆盖对应段落；
- 收到 `completed` 后以其中的 `revisions` 作为最终结果；
- 该接口不保存事件，断线后不能使用 `Last-Event-ID` 回放；如在 `completed` 前断线，
  调用方应重新提交原请求；
- 参数或鉴权错误发生在 SSE 建立前，按通用 JSON 错误结构返回；SSE 建立后的模型异常
  会使用可展示文本兜底，不因单个段落失败中断全文结果。

## 6. 查询任务状态

该接口只用于查询全文或单段落证据修订任务的运行状态、业务阶段和进度。用户划词接口不创建任务，不能使用该接口查询。

```http
GET /api/v1/talent-program/revision-jobs/{job_id}
```

### 入参

请求头：

```http
X-User-Id: <创建任务时使用的用户 ID>
```

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---|:---:|---|
| `job_id` | path | string | 是 | 任一创建接口返回的任务 ID |

请求示例：

```bash
curl "http://127.0.0.1:8000/api/v1/talent-program/revision-jobs/job_xxx" \
  -H "X-User-Id: user-001"
```

### 返回

```json
{
  "job_id": "job_9a5fb2cb7a6243e9871533f3f62167a2",
  "status": "RESULT_READY",
  "job_type": "FULL_DOCUMENT_REVISION",
  "workflow_code": "FULL_DOCUMENT_REVISION_V2",
  "current_stage": "RESULT_VALIDATION",
  "progress": 100,
  "warning_count": 1,
  "error_count": 0,
  "created_at": "2026-07-27T08:30:00+00:00",
  "completed_at": null
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `job_id` | string | 任务 ID |
| `status` | string | `CREATED`、`RUNNING`、`RESULT_READY`、`COMPLETED` 或 `FAILED` |
| `job_type` | string | `FULL_DOCUMENT_REVISION` 或 `SINGLE_PARAGRAPH_REVISION` |
| `workflow_code` | string | 当前任务采用的工作流版本，例如 `FULL_DOCUMENT_REVISION_V2` |
| `current_stage` | string/null | 当前动态业务阶段；任务刚创建时可能为 `null` |
| `progress` | integer | 任务进度，范围 `0`～`100` |
| `warning_count` | integer | 非致命警告数量 |
| `error_count` | integer | 致命错误数量 |
| `created_at` | string(date-time) | 任务创建时间 |
| `completed_at` | string(date-time)/null | `COMPLETED` 时的完成时间；`RESULT_READY` 时通常为 `null` |

当状态为：

- `RESULT_READY` 或 `COMPLETED`：可以读取结果；
- `CREATED` 或 `RUNNING`：继续等待；
- `FAILED`：停止等待，不再请求结果。

## 7. 查询任务结果

该接口统一返回全文和单段落证据修订结果。只有任务状态为 `RESULT_READY` 或 `COMPLETED` 时允许读取；其他状态返回 `409 RESULT_NOT_READY`。用户划词接口已通过 SSE 返回文本，不使用该接口。

```http
GET /api/v1/talent-program/revision-jobs/{job_id}/result
```

### 入参

请求头：

```http
X-User-Id: <创建任务时使用的用户 ID>
```

| 参数 | 位置 | 类型 | 必填 | 说明 |
|---|---|---|:---:|---|
| `job_id` | path | string | 是 | 任一创建接口返回的任务 ID |

请求示例：

```bash
curl "http://127.0.0.1:8000/api/v1/talent-program/revision-jobs/job_xxx/result" \
  -H "X-User-Id: user-001"
```

### 返回

结果根对象示例：

```json
{
  "job_id": "job_9a5fb2cb7a6243e9871533f3f62167a2",
  "status": "RESULT_READY",
  "scheme": {
    "scheme_name": "2026版人才培养方案",
    "major_name": "软件工程",
    "enrollment_year": 2026,
    "employment_region": "全国",
    "task_id": "mineru-task-123"
  },
  "diagnosed_at": "2026-08-04T08:35:00+00:00",
  "summary": {
    "paragraph_count": 2,
    "diagnosis_count": 2,
    "pass_diagnosis_count": 1,
    "actionable_diagnosis_count": 1,
    "affected_paragraph_count": 1,
    "revision_count": 1,
    "warning_count": 0
  },
  "timings_ms": {
    "pdf_parse_ms": 1200,
    "structure_analysis_ms": 850,
    "hypothesis_generation_ms": 6000,
    "web_retrieval_ms": 28000,
    "structured_retrieval_ms": 900,
    "result_projection_ms": 120,
    "total_ms": 65000
  },
  "outline": [
    {
      "section_id": "section-1",
      "parent_id": null,
      "level": 1,
      "title": "培养目标",
      "order": 0,
      "paragraph_ids": ["p-001", "p-002"],
      "status": "OPTIMIZE",
      "diagnosis_count": 2
    }
  ],
  "paragraphs": [
    {
      "paragraph_id": "p-001",
      "section_id": "section-1",
      "order": 0,
      "paragraph_type": "PARAGRAPH",
      "original_content": "原始段落内容。",
      "status": "OPTIMIZE",
      "diagnosis_ids": ["diag-001"],
      "revision_id": "rev-001",
      "proposed_content": "修改后的完整段落内容。"
    },
    {
      "paragraph_id": "p-002",
      "section_id": "section-1",
      "order": 1,
      "paragraph_type": "PARAGRAPH",
      "original_content": "要素完整、无需修改的原始段落。",
      "status": "PASS",
      "diagnosis_ids": ["diag-002"],
      "revision_id": null,
      "proposed_content": null
    }
  ],
  "diagnoses": [
    {
      "diagnosis_id": "diag-001",
      "section_id": "section-1",
      "paragraph_id": "p-001",
      "argument_id": "arg-001",
      "target_text": "需要核验或优化的文本",
      "finding_type": "OPTIMIZATION",
      "tag": {
        "code": "EVIDENCE_WEAK",
        "name": "证据不足"
      },
      "status": "OPTIMIZE",
      "status_name": "优化",
      "title": "补充政策依据并限定范围",
      "content": "已核验资料能够支持国家层面的原则性要求，但当前段落未说明其适用范围。本次建议补充可确认的政策原则，同时保留原有对象、数值和本地要求，不将地方案例表述为全国统一规则。",
      "effective_verdict": "SUPPORTED",
      "confidence": 0.86,
      "source_ids": ["source-001", "source-002"],
      "related_source_ids": [],
      "revision_id": "rev-001"
    },
    {
      "diagnosis_id": "diag-002",
      "section_id": "section-1",
      "paragraph_id": "p-002",
      "argument_id": null,
      "target_text": "要素完整、无需修改的原始段落。",
      "finding_type": "STRENGTH",
      "tag": {
        "code": "CONTENT_STRENGTH",
        "name": "内容良好"
      },
      "status": "PASS",
      "status_name": "符合",
      "title": "培养要素与实施路径衔接完整",
      "content": "该段已经完整说明培养对象、能力目标和实施路径，并将课程学习、实践训练与结果评价形成连续关系。现有内容未发现关键要素缺失、范围冲突或前后不一致，因此建议保留原文。",
      "effective_verdict": "SUPPORTED",
      "confidence": 0.90,
      "source_ids": [],
      "related_source_ids": [],
      "revision_id": null
    }
  ],
  "revisions": [
    {
      "revision_id": "rev-001",
      "section_id": "section-1",
      "paragraph_id": "p-001",
      "hypothesis_id": "hypothesis-001",
      "rewrite_type": "EVIDENCE_BACKED",
      "action": "REPLACE",
      "target": "完整段落 p-001",
      "original_text": "原始段落内容。",
      "proposed_text": "修改后的完整段落内容。",
      "reason": "补充了已核验的国家层面原则，并明确其与当前段落的关系；原有对象、数值、适用范围和更严格的本地要求均保持不变。",
      "basis": "依据已准入的政策资料和当前数据库样本。政策资料仅支持原则性要求，结构化结果仅反映已收录样本，均不授权将地方案例、样本趋势或其他教育层次要求直接写成当前方案的普遍规则。",
      "source_ids": ["source-001", "source-002"],
      "related_source_ids": [],
      "structured_result_ids": ["sr-001"]
    }
  ],
  "sources": [
    {
      "source_id": "source-001",
      "source_type": "WEB",
      "admission_status": "ACCEPTED",
      "title": "教育部相关文件",
      "url": "https://example.gov.cn/policy",
      "snippet": "与当前修改直接相关的可定位引文。",
      "file_id": null,
      "chunk_id": null,
      "structured_result_id": null
    },
    {
      "source_id": "source-002",
      "source_type": "STRUCTURED",
      "admission_status": "ACCEPTED",
      "title": "区域岗位样本查询",
      "url": null,
      "snippet": "当前数据库样本中的岗位数量和薪资区间。",
      "file_id": null,
      "chunk_id": null,
      "structured_result_id": "sr-001"
    }
  ],
  "structured_snapshots": [
    {
      "structured_result_id": "sr-001",
      "redis_key": "hypoargus:structured:job_xxx:sr-001",
      "paragraph_id": "p-001",
      "task_ids": ["job_xxx:task:1"],
      "scenario_key": "industry_monthly_job_trend",
      "tool_name": "query_industry_monthly_job_trend",
      "query_summary": "按行业和月份查询岗位样本数量及平均薪资",
      "result_summary": "当前数据库样本覆盖指定行业和时间范围；结果仅代表已收录样本。",
      "data_type": "TABLE",
      "row_count": 5,
      "column_count": 4,
      "page_size": 100,
      "page_count": 1
    }
  ],
  "warnings": []
}```

### 字段说明

以下使用点号表示嵌套字段，`[]` 表示数组元素。

| 字段 | 类型 | 说明 |
|---|---|---|
| `job_id` | string | 任务 ID |
| `status` | string | 返回结果时为 `RESULT_READY` 或 `COMPLETED` |
| `scheme` | object | 任务对应的培养方案信息 |
| `scheme.scheme_name` | string | 培养方案名称 |
| `scheme.major_name` | string | 专业名称 |
| `scheme.enrollment_year` | integer | 入学年份 |
| `scheme.employment_region` | string | 就业区域 |
| `scheme.task_id` | string/null | MinerU 任务 ID；文本方式和单段落任务为 `null` |
| `diagnosed_at` | string(date-time) | 结果生成时间 |
| `summary` | object | 结果数量汇总 |
| `summary.paragraph_count` | integer | `paragraphs` 数量 |
| `summary.diagnosis_count` | integer | 全部诊断数量，包括 `PASS`、`OPTIMIZE` 和 `FIX` |
| `summary.pass_diagnosis_count` | integer | `status=PASS` 的正向诊断数量 |
| `summary.actionable_diagnosis_count` | integer | `status=OPTIMIZE` 或 `FIX` 的可行动诊断数量 |
| `summary.affected_paragraph_count` | integer | 至少包含一条 `OPTIMIZE` 或 `FIX` 诊断的去重段落数，与修订是否通过质量校验无关 |
| `summary.revision_count` | integer | 已生成并通过质量校验的 `revisions` 数量；可能小于 `affected_paragraph_count` |
| `summary.warning_count` | integer | `warnings` 数量 |
| `timings_ms` | object | 各阶段耗时，键值单位均为毫秒；单段任务可能只返回 `total_ms` |
| `outline` | array<object> | 章节目录；单段任务通常为空数组 |
| `outline[].section_id` | string | 章节 ID |
| `outline[].parent_id` | string/null | 父章节 ID |
| `outline[].level` | integer | 标题层级，范围 `1`～`6` |
| `outline[].title` | string | 章节标题 |
| `outline[].order` | integer | 章节顺序 |
| `outline[].paragraph_ids` | array<string> | 章节包含的段落 ID |
| `outline[].status` | string | 章节状态 |
| `outline[].diagnosis_count` | integer | 章节下的全部诊断数量，包括 PASS 正向诊断；不得据此判断章节一定存在问题 |
| `paragraphs` | array<object> | 全文任务返回全部切分段落；单段任务固定返回一个段落 |
| `paragraphs[].paragraph_id` | string | 段落 ID |
| `paragraphs[].section_id` | string/null | 所属章节 ID |
| `paragraphs[].order` | integer | 段落顺序 |
| `paragraphs[].paragraph_type` | string | 段落类型 |
| `paragraphs[].original_content` | string | 未修改的原始段落 |
| `paragraphs[].status` | string | 段落诊断状态 |
| `paragraphs[].diagnosis_ids` | array<string> | 关联的诊断 ID；所有有效返回段落至少包含一条诊断，PASS 段落关联正向诊断 |
| `paragraphs[].revision_id` | string/null | 关联的修订 ID；PASS 或重写未通过质量校验时为 `null` |
| `paragraphs[].proposed_content` | string/null | 通过质量校验的完整修改文本；PASS 或重写未通过质量校验时为 `null` |
| `diagnoses` | array<object> | 诊断列表 |
| `diagnoses[].diagnosis_id` | string | 诊断 ID |
| `diagnoses[].section_id` | string/null | 所属章节 ID |
| `diagnoses[].paragraph_id` | string | 所属段落 ID |
| `diagnoses[].argument_id` | string/null | 论点或论据 ID；段落级或 PASS 正向诊断可以为 `null` |
| `diagnoses[].target_text` | string | 当前诊断针对的原文或假说文本 |
| `diagnoses[].finding_type` | string | 发现类型 |
| `diagnoses[].tag` | object | 前端展示标签 |
| `diagnoses[].tag.code` | string | 标签编码 |
| `diagnoses[].tag.name` | string | 标签名称，最长 12 个字符 |
| `diagnoses[].status` | string | 诊断状态 |
| `diagnoses[].status_name` | string | 状态中文名称 |
| `diagnoses[].title` | string | 诊断标题，最长 40 个字符 |
| `diagnoses[].content` | string | 用户可见的诊断结论，说明段落优势或问题、判断依据、处理方向和保留边界，最长 300 个字符 |
| `diagnoses[].effective_verdict` | string | 生效的证据判定 |
| `diagnoses[].confidence` | number | 置信度，范围 `0`～`1` |
| `diagnoses[].source_ids` | array<string> | 诊断引用的来源 ID |
| `diagnoses[].related_source_ids` | array<string> | 仅与问题相关、但不构成直接支持或反驳的来源 ID |
| `diagnoses[].revision_id` | string/null | 关联的修订 ID；PASS 或重写未通过质量校验时为 `null` |
| `revisions` | array<object> | 通过质量校验的段落修订建议 |
| `revisions[].revision_id` | string | 修订 ID |
| `revisions[].section_id` | string/null | 所属章节 ID |
| `revisions[].paragraph_id` | string | 被修改的段落 ID |
| `revisions[].hypothesis_id` | string/null | 关联假说 ID；纯编辑型修订为 `null` |
| `revisions[].rewrite_type` | string | 修订类型 |
| `revisions[].action` | string | 修订动作 |
| `revisions[].target` | string | 可读的修改范围 |
| `revisions[].original_text` | string | 修改前的完整段落 |
| `revisions[].proposed_text` | string | 修改后的完整段落 |
| `revisions[].reason` | string | 对最终已通过质量校验的实际修改进行说明，包括改了什么、采用何种编辑方式以及保留了什么 |
| `revisions[].basis` | string | 用户可见的修改依据摘要，说明文内依据、外部证据或结构化结果的核心支持内容及适用边界 |
| `revisions[].source_ids` | array<string> | 修订引用的来源 ID |
| `revisions[].related_source_ids` | array<string> | 可供展示的相关/待核验资料 ID；不授权正文新增外部事实 |
| `revisions[].structured_result_ids` | array<string> | 当前修订实际采用的结构化结果 ID；均应指向 `structured_snapshots[].structured_result_id` |
| `sources` | array<object> | 被诊断或修订实际引用的证据来源 |
| `sources[].source_id` | string | 来源 ID |
| `sources[].source_type` | string | 来源类型 |
| `sources[].admission_status` | string | 来源准入状态 |
| `sources[].title` | string/null | 来源标题 |
| `sources[].url` | string/null | Web 来源 URL |
| `sources[].snippet` | string | 实际使用的可定位引文 |
| `sources[].file_id` | string/null | 知识库文件 ID |
| `sources[].chunk_id` | string/null | 知识库切片 ID |
| `sources[].structured_result_id` | string/null | 结构化查询结果快照 ID |
| `structured_snapshots` | array<object> | 成功执行的结构化查询结果快照元数据 |
| `structured_snapshots[].structured_result_id` | string | 结构化结果快照 ID |
| `structured_snapshots[].redis_key` | string | 后端读取完整结构化明细使用的 Redis Key；只有写入成功的已选结果才返回 |
| `structured_snapshots[].task_ids` | array<string> | 触发该结构化查询的内部任务 ID，仅用于后端追踪 |
| `structured_snapshots[].tool_name` | string | 实际执行的已注册只读查询工具名称 |
| `structured_snapshots[].query_summary` | string | 查询条件与目标的简要说明 |
| `structured_snapshots[].result_summary` | string | 结构化结果的自然语言摘要及适用范围 |
| `structured_snapshots[].paragraph_id` | string | 关联段落 ID |
| `structured_snapshots[].scenario_key` | string | 结构化查询场景标识 |
| `structured_snapshots[].data_type` | string | `SCALAR`、`LIST` 或 `TABLE` |
| `structured_snapshots[].row_count` | integer | 行数 |
| `structured_snapshots[].column_count` | integer | 列数 |
| `structured_snapshots[].page_size` | integer | Redis 分页大小 |
| `structured_snapshots[].page_count` | integer | Redis 分页数量 |
| `warnings` | array<object> | 非致命警告 |
| `warnings[].code` | string | 警告编码 |
| `warnings[].message` | string | 警告说明 |
| `warnings[].stage` | string | 产生警告的业务阶段 |
| `warnings[].paragraph_ids` | array<string> | 受影响的段落 ID |
| `warnings[].details` | object | 重试次数、失败段落等扩展数据 |

`timings_ms` 可能包含：

```text
pdf_parse_ms
structure_analysis_ms
hypothesis_generation_ms
web_retrieval_ms
kb_retrieval_ms
structured_retrieval_ms
evidence_judge_ms
citation_projection_ms
recovery_ms
evidence_backed_rewrite_ms
safe_editorial_rewrite_ms
result_projection_ms
total_ms
```

### 枚举说明

内容状态 `outline[].status`、`paragraphs[].status`、`diagnoses[].status`：

- `PASS`：无需修改；仍返回一条 `STRENGTH` 正向诊断说明保留原因。
- `OPTIMIZE`：可以使用，但建议优化。
- `FIX`：存在明确问题，需要修正。

段落类型 `paragraphs[].paragraph_type`：

- `PARAGRAPH`：普通正文。
- `LIST`：列表。
- `TABLE`：表格。
- `IMAGE`：图片。
- `HEADING`：标题。
- `SECTION_BLOCK`：同时包含标题、正文、列表、表格等内容的章节块。
- `OTHER`：其他类型。

发现类型 `diagnoses[].finding_type`：

- `STRENGTH`：得到支持的优势或有效内容。
- `OPTIMIZATION`：建议优化。
- `PROBLEM`：需要修正的问题。

证据判定 `diagnoses[].effective_verdict`：

- `SUPPORTED`：证据支持。
- `REFUTED`：证据反驳。
- `CONFLICT`：有效证据之间存在冲突。
- `INCONCLUSIVE`：证据不足，无法确定。
- `NO_EVIDENCE`：没有可用于外部判断的证据。

修订类型 `revisions[].rewrite_type`：

- `EVIDENCE_BACKED`：证据型修订，新增外部主张必须能通过 `source_ids` 定位到真实来源。
- `JUDGMENT_DRIVEN`：由 SearchAgent 的证据裁决和 RewritePolicy 驱动的修订。
- `DOCUMENT_INTERNAL`：由文内计算、段内一致性或语义锁驱动的修订。
- `SAFE_EDITORIAL`：编辑型修订，只优化结构、措辞和逻辑，不新增外部事实。
- `USER_INSTRUCTION`：用户划词或批注意见直接驱动的事实封闭重写，不进入 SearchAgent，`source_ids` 必须为空。

修订动作 `revisions[].action`：

- `REPLACE`：使用 `proposed_text` 替换原段落。
- `INSERT`：插入内容。
- `DELETE`：删除内容。

来源类型 `sources[].source_type`：

- `WEB`：网页来源。
- `KNOWLEDGE_BASE`：知识库来源。
- `STRUCTURED`：结构化查询来源。

来源准入状态 `sources[].admission_status`：

- `ACCEPTED`：已准入，可作为诊断或证据型重写依据。
- `DEGRADED`：已降级，仅用于展示或审计，不能单独解锁证据型重写。
- `SELF_SOURCE`：来自当前待修订文档，用于原文定位，不作为独立外部证据。

### 对象关联

- `outline[].paragraph_ids` 指向 `paragraphs[].paragraph_id`。
- `paragraphs[].section_id` 指向 `outline[].section_id`。
- `paragraphs[].diagnosis_ids` 指向 `diagnoses[].diagnosis_id`。
- `paragraphs[].revision_id` 指向 `revisions[].revision_id`。
- `diagnoses[].revision_id` 指向 `revisions[].revision_id`。
- `diagnoses[].source_ids`、`diagnoses[].related_source_ids`、`revisions[].source_ids`
  和 `revisions[].related_source_ids` 均指向 `sources[].source_id`。其中
  `related_source_ids` 只表示相关资料，不能解释为直接证据。
- `sources[].structured_result_id` 指向 `structured_snapshots[].structured_result_id`，并可用于读取 Redis 中的结构化明细。

关键一致性规则：

```text
summary.paragraph_count == paragraphs.length
summary.diagnosis_count == diagnoses.length
summary.pass_diagnosis_count
  == count(diagnoses where status == PASS)
summary.actionable_diagnosis_count
  == count(diagnoses where status in {OPTIMIZE, FIX})
summary.diagnosis_count
  == summary.pass_diagnosis_count + summary.actionable_diagnosis_count
summary.affected_paragraph_count
  == distinct count of paragraph_id where diagnosis.status in {OPTIMIZE, FIX}
summary.revision_count == revisions.length
summary.warning_count == warnings.length

revision.original_text == paragraph.original_content
revision.proposed_text == paragraph.proposed_content
revision.structured_result_ids
  is a subset of structured_snapshots.structured_result_id
```

`paragraphs[].proposed_content` 和 `revisions[].proposed_text` 只表示已经生成并通过质量校验的有效重写；没有有效重写时返回 `null`，不会使用原文冒充修订结果。


### 7.1 PASS、可行动诊断与修订对象的关系

`diagnosis_ids` 表示“诊断结论”，不再等同于“发现问题”。所有有效返回段落至少关联一条诊断：

- `PASS` 段落关联 `finding_type=STRENGTH` 的正向诊断，用于说明当前内容的优势及为什么无需修改；
- `OPTIMIZE` 或 `FIX` 段落关联可行动诊断；
- PASS 段落始终保持 `revision_id=null`、`proposed_content=null`；
- 可行动段落如果 Rewrite 失败或未通过质量校验，同样可能返回
  `revision_id=null`、`proposed_content=null`，但诊断对象仍然保留。

因此：

```text
diagnosis_count
=
pass_diagnosis_count
+
actionable_diagnosis_count

affected_paragraph_count
=
包含 OPTIMIZE/FIX 诊断的去重段落数

revision_count
=
最终通过质量校验的修订对象数
```

`revision_count` 可以小于 `affected_paragraph_count`。前端判断段落是否需要处理时，应使用
`paragraphs[].status`；判断是否存在可直接采用的修改文本时，应检查
`paragraphs[].revision_id` 和 `paragraphs[].proposed_content`。

`outline[].diagnosis_count` 包含 PASS 正向诊断，因此不得使用
`diagnosis_count > 0` 判断章节存在问题，章节状态以 `outline[].status` 为准。

### 7.2 Diagnosis、Reason 与 Basis 的展示语义

三个字段职责不同：

- `diagnoses[].content`：诊断结论。说明当前段落具体写得好或存在什么问题、依据是什么、为什么判定为 PASS/OPTIMIZE/FIX，以及建议的处理方向；
- `revisions[].reason`：实际修改说明。只描述最终通过质量校验的文本具体改了什么、采用了什么编辑方式、哪些原有内容保持不变；
- `revisions[].basis`：修改依据摘要。说明实际采用的文内依据、外部资料或结构化结果能够支持什么，以及不能外推到什么范围。

这些字段是用户可见的决策与证据摘要，不是模型隐藏 Chain of Thought（思维链）。前端可以使用“修订依据”“修订理由”或“AI 分析说明”等名称展示，但不应将其描述为完整模型推理过程。

不同修订路线的 `basis` 语义：

- `DOCUMENT_INTERNAL`：指出原文内部的重复、结构、衔接或一致性问题，并明确未使用外部资料、不得新增政策、数据或事实；
- `EVIDENCE_BACKED`：概括已选来源的核心支持内容，并说明地区、教育层次、机构类型、政策权限、时间或样本范围等适用边界；
- 使用 Structured Query 时：说明查询维度、时间/地区/样本范围、核心结果和不能代表的总体范围。

### 7.3 结构化结果选择、Redis 与引用关系

结构化查询采用“Judgment 选中后再持久化”的闭环：

```text
结构化候选成功
→ Judgment 选择 structured_result_id
→ 仅持久化已选结果
→ 返回 redis_key 和 structured_snapshots
→ Revision 通过 structured_result_ids 引用
```

规则：

- `NO_MATCH`：没有相关已注册场景，不执行 SQL，不返回快照；
- `NO_DATA`：场景适用但查询无数据，不返回可用快照，不阻塞 Web 检索；
- 查询成功但未被 Judgment 选中：不写 Redis，不进入最终 `structured_snapshots`；
- 已选结果写入 Redis 成功：返回 `redis_key`，并允许
  `revisions[].structured_result_ids` 引用；
- Redis 写入失败：不返回伪造 Key，相关 ID 会从最终可用快照和 Revision 引用中移除，并通过 `warnings` 返回降级信息。

当前 Redis TTL 为 60 天，即 `5,184,000` 秒。调用方不应自行拼接 Redis Key，应使用接口返回的 `structured_snapshots[].redis_key`。

对象关联补充：

- `revisions[].structured_result_ids` 指向
  `structured_snapshots[].structured_result_id`；
- `sources[].structured_result_id` 指向同一快照；
- `structured_snapshots[].redis_key` 用于后端读取完整分页数据；
- 用户可见说明优先使用 `result_summary`，不应直接展示原始 JSON、工具参数或 Redis Key。

## 8. Langfuse 后端可观测性

本节供后端开发与运维使用，前端无需处理。人才培养方案接口与 CLI 使用同一套 Langfuse callback，但 API 入口必须显式注入 callback。配置以下环境变量后，全文、单段落和用户划词重写产生的 LLM/LangGraph 运行会写入 Langfuse：

```text
LANGFUSE_PUBLIC_KEY
LANGFUSE_SECRET_KEY
LANGFUSE_BASE_URL
```

追踪关联规则：

- `langfuse_session_id = job_id`：同一个异步任务的多个执行片段在 Langfuse Session 中聚合。
- `langfuse_user_id = X-User-Id`：按业务用户检索。
- 全文标签包含 `talent-program`、`full-document-revision` 和执行阶段。
- 单段落标签包含 `talent-program`、`single-paragraph-revision` 和执行阶段。
- Trace metadata 同时记录 `job_id`、`job_type`、`workflow_code` 和 `phase`。

全文任务因 LangGraph interrupt/resume 可能产生两个根 Trace：

```text
document-structure：文档解析与结构分析，运行至 HITL-1 暂停
evidence-revision：继续执行核验项生成、检索、证据裁决和重写
```

两条 Trace 使用相同 `langfuse_session_id=job_id`，应在 Langfuse 的 Session 维度联合查看。单段落任务可能按 `evidence-extraction`、`source-retrieval`、`paragraph-rewrite` 形成多个执行片段，同样通过 `job_id` 聚合。

若 CLI 可以看到 Trace、接口任务看不到，优先检查：

1. 服务是否已重启并加载最新代码；
2. `server.py` 是否把 `langfuse_handler` 同时传入 `LangGraphBusinessEngine` 和 `create_app`；
3. 服务进程的工作目录下 `.env` 是否可读，或三个环境变量是否已直接导出；
4. 新建任务后是否按响应中的 `job_id` 在 Langfuse Session 中查询；旧任务不会补生成 Trace。
