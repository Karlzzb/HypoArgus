# rewrite 节点 promptfoo

测 **真实生产重写 prompt（`QwenRewriteLlmClient.draft`）+ 产品给的新规范（《报告智能体文档类型目录范例》）** 的产出文风符合度。

## 文件

| 文件 | 作用 |
|---|---|
| `promptfooconfig.yaml` | 主配置：SUT provider、3 个测试用例、断言 |
| `provider_rewrite.py` | custom python SUT provider——调真实 `draft`，把 `spec_*.md` 作 `style_guide_prose` 喂进去 |
| `spec_人才培养方案.md` | 新规范·人才培养方案（P1）段，作 style_guide |
| `spec_汇报材料.md` | 新规范·汇报材料（P2）段，作 style_guide |

## 运行

```bash
cd promptfoo/rewrite
npx promptfoo@latest eval --no-cache   # 跑评测（真实调 DashScope，消耗 token）
npx promptfoo@latest view               # 打开本地看板对比各用例输出
```

前提：仓库根 `.env` 里 `DASHSCOPE_API_KEY` / `DASHSCOPE_MODEL` 已配（你已配）。conda 环境 `HypoArgus` 已装依赖。`provider_rewrite.py` 会自动 `load_dotenv` + 把 `src/`、`tests/` 加进 `sys.path`。

## 测的是什么

- **SUT**：`provider_rewrite.py` 直接 import 仓库的 `QwenRewriteLlmClient` + `build_qwen_chat_model`，对每个用例构造 `RewriteLoopInput`（复用 `tests/_real_subagent_fixtures` 的 ARGUMENT/CITATION/session_context）调 `client.draft(inp, style_guide_prose=<spec>)`。**不是另写一份假 prompt**，测的是真实生产 prompt。
- **style_guide**：用 `spec_*.md`（产品规范）替代包内默认的 `style_guide.md`，喂给 draft prompt——这正是"用新规范做重写规范"的落点。
- **断言**：
  - `python` 非空（`len(output) > 30`）
  - `python` 无模糊/抒情词（大约/许多/比较好/深感/令人振奋…）
  - `llm-rubric` 文风符合度（grader 复用 DashScope qwen-turbo，按该文档类型文风维度判 PASS/FAIL）

## 3 个用例

1. 培养方案·培养目标（粗糙稿 → 规定性/动词精准/三维度）
2. 培养方案·职业面向（粗糙稿 → 表格化/对标岗位）
3. 汇报材料·项目目标（真实段，自《"智物"产教融合分析平台论证报告》→ 决策性公文/观点前置/数据锚定）

## 排错（promptfoo 版本差异）

- **SUT provider id 语法**：写的是 `id: python:./provider_rewrite.py`。若报"unknown provider python"，改试 `id: file://./provider_rewrite.py` 或 `id: 'python:provider_rewrite.py'`（去掉 `./`）。`provider_rewrite.py` 同时导出了 `call_api` 与 `call_prompt` 两个签名以兼容。
- **llm-rubric grader**：用 `openai:qwen-turbo` + `apiBaseUrl` 指 DashScope。若 `${DASHSCOPE_API_KEY}` 插值不生效，临时方案：
  ```bash
  export OPENAI_API_KEY="$DASHSCOPE_API_KEY"
  export OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
  ```
  然后把 yaml 里 `provider: *grader` 换成 `provider: openai:qwen-turbo`（不带 config，走默认 env）。
- **若只想先跑确定性断言、跳过 LLM 判分**：把每个用例里 `- type: llm-rubric ...` 那段注释掉，先跑两条 `python` 断言验证 SUT 通路。

## 已知边界（后续可补）

- 现用 `tests/_real_subagent_fixtures` 的 **ARGUMENT/CITATION（职业面向主题）** 作占位证据喂 draft。它与培养目标/汇报材料段内容不匹配，但文风断言不评具体内容（rubric 明确"岗位/课程名不同不扣分"），故可用。要测"证据编织质量"（`[[source_id]]` 标记是否准确），需先用真实 parse+retrieval 跑出 per-段 arguments/citations 再喂入。
- 新规范 4 类里，目前覆盖 **人才培养方案（P1）+ 汇报材料（P2）**（有真实样本）。补 **调研报告（P0）/学术论文（P2）** 只需：加 `spec_调研报告.md` / `spec_学术论文.md` + 对应测试用例。
- 现评的是 `draft`（单次 LLM 调用）；要评完整 full-loop（draft→lint→audit→revise 一次），把 `provider_rewrite.py` 里 `client.draft(...)` 换成 `run_rewrite_full_loop(client, inp, style_guide_path=spec_path)`（返回 envelope 含 `lint_report`，可加 style_linter 断言）。注意 style_linter 依赖 spec 含 YAML 块，新 spec 暂无，需补 YAML 才能启用代码 linter 断言。
