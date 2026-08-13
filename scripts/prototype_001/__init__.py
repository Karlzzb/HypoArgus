"""prototype_001 — keystone 风险门 throwaway 原型（issue #13）。

在 trace 文档上实测模型能否稳定产出「可证伪假说」与「合法 rewrite_map 条」，
分 thinking-off / thinking-on 两档，量产出率；顺带量准入错域丢规则与算术计算器
产 map 条的稳定性。本包为一次性原型，不进 ``src/`` 生产包；其确定性 checker
（结构卫生、map 合法性、不变量①、错域过滤、算术 map 构造）是后续 validator
端口（ticket #14/#16）的复用候选，故单独测试。

设计约定：
- checker 模块零三方依赖（仅 stdlib），保证可离线单测、不拉 langgraph/redis/torch。
- LLM 调用收敛在 ``llm_json.invoke_json``（移植自 HypoArgus-Writer ``src/llm/llm_json.py``，
  适配 langchain ``BaseChatModel``），thinking 旋钮复用
  ``infra.llm_adapters._thinking_extra_body``。
- 真实 LLM 跑由 ``DASHSCOPE_API_KEY`` 网关（与 ``test_real_llm_*`` 同形），缺凭证整模块跳过。
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
