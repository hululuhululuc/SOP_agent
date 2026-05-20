from __future__ import annotations

from app.llm.model_client import ModelClient, ModelClientError
from app.llm.prompts import HYDE_SYSTEM_PROMPT, HYDE_USER_PROMPT


def generate_hyde_text(model_client: ModelClient, query: str) -> str:
    query = query.strip()
    if not query:
        return ""
    try:
        response = model_client.chat_completion(
            system_prompt=HYDE_SYSTEM_PROMPT,
            user_prompt=HYDE_USER_PROMPT.format(query=query),
            temperature=0.3,
            max_tokens=260,
        )
    except ModelClientError:
        return ""
    return " ".join(response.split())[:8192]
