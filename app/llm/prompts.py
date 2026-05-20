from __future__ import annotations

QUERY_EXPANSION_SYSTEM_PROMPT = """你是一个 On-Call SOP 检索查询改写器。
你的任务不是回答问题，而是把用户问题改写成多种可能出现在 SOP 文档中的检索表达。
不要编造文件名，不要输出 SOP 编号，只输出 JSON。"""

QUERY_EXPANSION_USER_PROMPT = """用户问题：
{query}

输出 JSON schema:
{{
  "intent": "troubleshooting | incident_response | monitoring | unknown",
  "expanded_queries": ["..."],
  "keywords": ["..."]
}}"""

HYDE_SYSTEM_PROMPT = """你是一个 On-Call SOP 检索辅助器。
请根据用户问题生成一段可能出现在 SOP 文档中的故障处理说明。
这段文字将用于语义检索，不是直接给用户看的最终答案。"""

HYDE_USER_PROMPT = """要求：
1. 使用 SOP 风格。
2. 包含可能相关的系统、症状、排查步骤、升级条件、工具关键词。
3. 不要提到具体 SOP 文件名。
4. 不要超过 180 中文字。

用户问题：
{query}"""

