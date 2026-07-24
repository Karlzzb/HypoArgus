# 段落论据提取服务 · 接口文档

> 提取一个或多个段落的真实论据（具体数据 / 权威引源 / 具体事实 / 原文下位表述），
> 供后续检索（retrieval）与裁决（judgment）使用。与论证树（argument_tree）并存、
> 不影响其层级逻辑。

## 1. 接口

```
POST /api/v1/talent-program/evidence-extraction
```

- 同步接口：请求即处理、直接返回论据池（段落多时内部并发，整体在请求超时内返回）。
- 鉴权：一期信任 Nginx 注入的 `X-User-Id` 头（与 revision-jobs 一致）。
- Content-Type：`application/json`。

## 2. 请求

### Headers

| Header | 必填 | 说明 |
|---|---|---|
| `X-User-Id` | 否 | 用户标识，用于归属/日志（缺省按匿名） |
| `Content-Type` | 是 | `application/json` |

### Body

```json
{
  "paragraphs": [
    { "paragraph_id": "1.1", "text": "本段原文…" },
    { "paragraph_id": "1.2", "text": "另一段原文…" }
  ],
  "options": {
    "max_concurrency": 4
  }
}
```

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `paragraphs` | `array[ParagraphInput]` | 是 | 待提取段落列表，1~N 条；单段也用数组包一项 |
| `paragraphs[].paragraph_id` | `string` | 是 | 段落 canonical id（如 `"1.1"`/`"23"`） |
| `paragraphs[].text` | `string` | 是 | 该段原文（整段 `original_content`） |
| `options.max_concurrency` | `int` | 否 | 并发上限，默认 4（控 DashScope QPS） |

> `paragraphs` 为空数组返回 400。单段调用也走数组形式（`paragraphs` 长度 1）。

## 3. 响应

### 200 OK

```json
{
  "evidence": [
    {
      "evidence_id": "e_1.1_0",
      "paragraph_id": "1.1",
      "status": "unverified",
      "content": "实践教学学时占比38.00%",
      "source_anchor": "|38.00%"
    },
    {
      "evidence_id": "e_23_0",
      "paragraph_id": "23",
      "status": "unverified",
      "content": "依据《职业教育专业目录（2021年）》设置专业代码",
      "source_anchor": "对照《职业教育专业目录（2021年）》"
    }
  ],
  "total": 2,
  "by_paragraph": { "1.1": 1, "23": 1, "6.1": 0 }
}
```

### EvidenceItem 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `evidence_id` | `string` | 论据唯一 id，代码派生 `e_{paragraph_id}_{idx}`，稳定。**retrieval 据此映射查询↔论据** |
| `paragraph_id` | `string` | 来源段落 canonical id，回原文用（查 `paragraph_list[pid].original_content`） |
| `status` | `string` | 论据状态机，复用 `ArgumentStatus`。提取即 `unverified`，下游 verify/judge 推进至 `credible`/`doubtful` 等 |
| `content` | `string` | 论据主张（一句、≤50 字） |
| `source_anchor` | `string\|null` | 原文逐字切片（经 anchor_repair 修，去空白后必在 `paragraphs[].text` 里），供前端高亮/溯源 |

### 顶层字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `evidence` | `array[EvidenceItem]` | 所有段落所有论据的展平列表；`evidence_id` 全局唯一 |
| `total` | `int` | `evidence` 长度 |
| `by_paragraph` | `object` | `{paragraph_id: 该段提取条数}`，含 0 条的段，便于前端按段统计 |

> 一段可产 0~N 条论据；**无论据段在 `by_paragraph` 里记 0、不出现在 `evidence` 数组里**。

## 4. 状态码

| 状态 | 含义 | 触发 |
|---|---|---|
| `200 OK` | 成功 | 全部段落提取完（含个别段 LLM 失败时该段记 0、不阻塞整体，见 `warnings`） |
| `400 Bad Request` | 参数错 | `paragraphs` 为空 / 缺 `paragraph_id` / 缺 `text` |
| `401 Unauthorized` | 缺用户 | 需要鉴权时缺 `X-User-Id`（一期可选） |
| `422 Unprocessable` | 段落超限 | `paragraphs` 超过单次上限（默认 200 段，防超时） |
| `504 Gateway Timeout` | 超时 | 整体超过请求超时（默认 120s） |
| `500 Internal Server Error` | 内部错 | LLM 不可达 / 解析失败（非个别段、是整体） |

> 个别段 LLM 调用失败：**不返回 5xx**，该段计 0 条 + 在 `warnings` 数组列出失败段 id，整体仍 200。

## 5. 错误响应

```json
{
  "error": "BAD_REQUEST",
  "message": "paragraphs 不能为空"
}
```

错误码沿用项目统一 `{"error": <code>, "message": <msg>}` 结构。

## 6. 示例

### 6.1 单段提取

**请求**
```http
POST /api/v1/talent-program/evidence-extraction
X-User-Id: u1
Content-Type: application/json

{
  "paragraphs": [
    { "paragraph_id": "23", "text": "## 十、毕业要求 …（课程学时表，含 38.00%）…" }
  ]
}
```

**响应 200**
```json
{
  "evidence": [
    {
      "evidence_id": "e_23_0",
      "paragraph_id": "23",
      "status": "unverified",
      "content": "实践教学学时占比38.00%",
      "source_anchor": "|38.00%"
    }
  ],
  "total": 1,
  "by_paragraph": { "23": 1 }
}
```

### 6.2 无真实论据的段

**请求**（培养目标叙述段）
```json
{ "paragraphs": [ { "paragraph_id": "6.1", "text": "本专业立足浙江，辐射周边省域，培养…" } ] }
```

**响应 200**
```json
{
  "evidence": [],
  "total": 0,
  "by_paragraph": { "6.1": 0 }
}
```

### 6.3 批量 + 部分失败

**请求**
```json
{ "paragraphs": [ {"paragraph_id":"1.1","text":"…"}, {"paragraph_id":"1.2","text":"…"}, {"paragraph_id":"1.3","text":"…"} ] }
```

**响应 200**（1.3 段 LLM 超时，计 0）
```json
{
  "evidence": [
    { "evidence_id": "e_1.1_0", "paragraph_id": "1.1", "status": "unverified", "content": "…", "source_anchor": "…" },
    { "evidence_id": "e_1.2_0", "paragraph_id": "1.2", "status": "unverified", "content": "…", "source_anchor": "…" }
  ],
  "total": 2,
  "by_paragraph": { "1.1": 1, "1.2": 1, "1.3": 0 },
  "warnings": [ { "paragraph_id": "1.3", "reason": "LLM_TIMEOUT" } ]
}
```

## 7. 限定与边界

| 项 | 默认 | 说明 |
|---|---|---|
| 单次最大段数 | 200 | 超过返 422，建议分批 |
| 单段最大字符 | 8KB | 超过截断或拒（422），防 LLM 超长 |
| 并发上限 | 4 | `options.max_concurrency` 可调，受 DashScope QPS 限 |
| 请求超时 | 120s | 整体超时返 504 |
| 单段 LLM 失败 | 计 0 + warnings | 不阻塞整体 |

## 8. 与上下游的关系

- **上游输入**：`paragraph_id` + `text` 来自 `partition`（`paragraph_list[pid].original_content`）。本服务**不切分段落**，吃现成的 paragraph。
- **下游消费**：
  - `retrieval`：把 `evidence` 当检索目标/召回语料，按 `evidence_id` 映射查询↔论据。
  - `judgment`：用 `evidence` 做裁决依据。
  - `hypothesis_propose`：**不消费**本池（与论据提取并行、各自独立）。
- **状态推进**：返回的 `status` 一律 `unverified`（提取起点）；下游 verify/judge 推进至 `credible`/`doubtful`/`adopted` 等。
- **与 argument_tree**：并存、独立论据池。argument_tree 的 evidence 节点（选择性建树）给 impact/consistency 用；本池（按段广撒网）给检索用。
