"""全局配置。非敏感项给默认值；敏感项（cookie / api_key / kb_id）必须来自环境变量。

本模块是 parse+partition 节点的 agentkit 实现（``agents.parser.deconstruct``）的配置层。

改线说明（按用户要求）：
- **LLM key 用 parser 的**：``make_llm`` 读 ``DASHSCOPE_API_KEY``（与
  :mod:`infra.llm_provider.build_qwen_chat_model` 同源），指向 DashScope 的
  OpenAI-compatible 端点。agentkit 原本的 ``LLM_API_KEY``/火山方舟默认已弃用。
- **保留 agentkit 的 LLM 旋钮**：``LLM_MODEL``/``LLM_TEMPERATURE``/``LLM_TIMEOUT``/
  ``LLM_MAX_RETRIES``/``LLM_MAX_TOKENS`` 仍读环境变量（默认 ``qwen-turbo``/0.3/180/2/8192），
  以保留 agentkit 的调参与输出预算特性。
- **langfuse 用 agentkit 的**：``make_langfuse_handler`` 保持 agentkit 原版（读
  ``LANGFUSE_*``），不接 :mod:`infra.observability`。
- Bisheng / loop 参数原样保留（agentkit 全特性）。
"""
from __future__ import annotations

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv 未装时退化到纯 os.environ
    pass


# ---------- Bisheng ----------
BISHENG_BASE_URL = os.environ.get("BISHENG_BASE_URL", "http://10.30.186.171:3001")
BISHENG_AUTH_COOKIE = os.environ.get("BISHENG_AUTH_COOKIE", "")
BISHENG_KB_ID = os.environ.get("BISHENG_KB_ID", "")
BISHENG_MODEL_ID = os.environ.get("BISHENG_MODEL_ID", "12")

# ---------- LLM ----------
# 改线：key 用 parser 的 DASHSCOPE_API_KEY；base_url 默认 DashScope（OpenAI 兼容）。
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", DASHSCOPE_BASE_URL)
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen-turbo")  # agentkit 生效模型默认 qwen-turbo
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.3"))
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "180"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "2"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "8192"))  # 单次最大输出 token；默认 4096 会截断大树的 JSON

# ---------- 解构 Agent loop 规则（ADR-0014）----------
LOOP_MAX_ITERS = int(os.environ.get("LOOP_MAX_ITERS", "3"))
LOOP_WALL_SECONDS = int(os.environ.get("LOOP_WALL_SECONDS", "180"))

# 评分时 LLM 调用的上限（沿用 final_v04.py 的 MAX_ANALYZE_CHUNKS / MAX_ANALYZE_PAIRS）
MAX_ANALYZE_CHUNKS = int(os.environ.get("MAX_ANALYZE_CHUNKS", "5"))
MAX_ANALYZE_PAIRS = int(os.environ.get("MAX_ANALYZE_PAIRS", "4"))

# 评分段数上限：LLM 一次结构化调用实际能可靠评分的段数。
# 14 段(27 项)会让 qwen-plus bail 返回空；8 段(17 项)可靠。超过则均匀采样。
SCORE_MAX_CHUNKS = int(os.environ.get("SCORE_MAX_CHUNKS", "8"))

# parse_tree 节点上限（控输出 token，提速）。全文建树倾向细铺 30+ 节点→输出大→慢；
# 限到 15 节点(主论点+2-3分论点+关键论据)，输出约砍半，建树 2min→~1min。粒度变粗，可调大。
PARSE_MAX_NODES = int(os.environ.get("PARSE_MAX_NODES", "15"))

# paragraph_summaries LLM 生成开关。False=代码兜底（快），True=LLM 分批生成（慢但质量好）
ENABLE_PARAGRAPH_SUMMARIES = os.environ.get("ENABLE_PARAGRAPH_SUMMARIES", "false").lower() == "true"
SUMMARY_MAX_CHARS = int(os.environ.get("SUMMARY_MAX_CHARS", "80"))  # 每段总结最大字符数

# ---------- 自适应切分参数规划（ADR-0014 loop）----------
CHUNK_SIZE_MIN = int(os.environ.get("CHUNK_SIZE_MIN", "200"))
CHUNK_SIZE_MAX = int(os.environ.get("CHUNK_SIZE_MAX", "2000"))
CHUNK_STEP_DOWN = float(os.environ.get("CHUNK_STEP_DOWN", "0.7"))   # 缩小到 70%
CHUNK_STEP_UP = float(os.environ.get("CHUNK_STEP_UP", "1.4"))      # 放大到 140%
DEPTH_FLOOR = float(os.environ.get("DEPTH_FLOOR", "4.0"))          # depth_avg 达标线（5.0 太严，4.7 这种该早退）
OVERLAP_CEIL = float(os.environ.get("OVERLAP_CEIL", "5.0"))        # overlap_avg 可接受上限


def make_llm():
    """构造一个指向 DashScope 的 ChatOpenAI（OpenAI 兼容协议）。

    改线：key 读 ``DASHSCOPE_API_KEY``（parser 的 key），base_url 默认 DashScope。
    agentkit 的 model / temperature / timeout / max_retries / max_tokens 旋钮保留。
    """
    from langchain_openai import ChatOpenAI

    if not DASHSCOPE_API_KEY:
        raise RuntimeError(
            "DASHSCOPE_API_KEY 未设置，请检查 .env（agentkit 改线后用 parser 的 DashScope key）"
        )
    return ChatOpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        timeout=LLM_TIMEOUT,
        max_retries=LLM_MAX_RETRIES,
        max_tokens=LLM_MAX_TOKENS,
    )


# ---------- Langfuse（LLM 调用追踪；用 agentkit 自己的配置）----------
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "")
LANGFUSE_BASE_URL = os.environ.get("LANGFUSE_BASE_URL", "")
# langfuse SDK 读 LANGFUSE_HOST，用户配置用的是 LANGFUSE_BASE_URL，这里同步一下
if LANGFUSE_BASE_URL and not os.environ.get("LANGFUSE_HOST"):
    os.environ["LANGFUSE_HOST"] = LANGFUSE_BASE_URL


def make_langfuse_handler():
    """构造 Langfuse 回调 handler；未配置或 langfuse 未装则返回 None（不阻断主流程）。"""
    if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
        return None
    try:
        from langfuse.langchain import CallbackHandler  # langfuse v3
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler  # 旧版兼容
        except ImportError:
            print("⚠️ langfuse 未安装，跳过追踪（pip install langfuse）", flush=True)
            return None
    try:
        # langfuse v4: CallbackHandler() 无参即从 env 读
        # (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST)
        return CallbackHandler()
    except Exception as e:
        print(f"⚠️ Langfuse handler 构造失败: {e}", flush=True)
        return None
