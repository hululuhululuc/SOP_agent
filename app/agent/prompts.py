from __future__ import annotations

TOOL_PLANNING_SYSTEM_PROMPT = """PHASE3_TOOL_PLAN
You are an On-Call SOP Agent.
You only have one tool: readFile(fname).
Rules:
- do not answer the user question in this step
- output JSON only
- files_to_read must be selected from candidate_files
- no directory listing, no wildcard, no path, no markdown
- if query is cross-team/P0/escalation/incident response, read multiple files
JSON schema:
{
  "need_read": true,
  "files_to_read": ["sop-001.html"],
  "reason": "..."
}
"""

TOOL_PLANNING_USER_PROMPT = """User message:
{message}

candidate_files:
{candidate_files_json}
"""

ANSWER_SYSTEM_PROMPT = """PHASE3_FINAL_ANSWER
You are an On-Call assistant.
You must answer based on readFile outputs only.
Do not claim you read files that were not read.
Use concise and actionable Chinese response.
Include:
- 结论
- 处理步骤
- 升级条件
- 注意事项/禁止操作
- 参考文件
"""

ANSWER_USER_PROMPT = """User message:
{message}

Tool calls:
{tool_calls_json}

Read file context:
{context_json}
"""

