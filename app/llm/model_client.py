from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx


class ModelClientError(RuntimeError):
    pass


class ModelClient(Protocol):
    configured: bool
    chat_model_name: str | None
    embedding_model_name: str | None

    def chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 400,
    ) -> str: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(slots=True)
class OpenAICompatibleModelClient:
    api_key: str | None
    api_base: str | None
    chat_model_name: str | None
    embedding_model_name: str | None
    timeout_seconds: float = 60.0

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.api_base and self.chat_model_name and self.embedding_model_name)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _chat_url(self) -> str:
        if not self.api_base:
            raise ModelClientError("Missing MODEL_API_BASE")
        return self.api_base.rstrip("/") + "/chat/completions"

    def _embedding_url(self) -> str:
        if not self.api_base:
            raise ModelClientError("Missing MODEL_API_BASE")
        return self.api_base.rstrip("/") + "/embeddings"

    def chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 400,
    ) -> str:
        if not self.configured:
            raise ModelClientError("Semantic search model API is not configured")
        payload = {
            "model": self.chat_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self._chat_url(), headers=self._headers(), json=payload)
                response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ModelClientError("Invalid chat response format")
            return content
        except httpx.HTTPError as exc:
            raise ModelClientError(f"chat completion failed: {exc.__class__.__name__}") from exc
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelClientError("chat completion response parse failed") from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.configured:
            raise ModelClientError("Semantic search model API is not configured")
        if not texts:
            return []
        payload = {
            "model": self.embedding_model_name,
            "input": texts,
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self._embedding_url(), headers=self._headers(), json=payload)
                response.raise_for_status()
            data = response.json()
            rows = data.get("data", [])
            if not isinstance(rows, list):
                raise ModelClientError("invalid embeddings response data")
            embeddings: list[list[float]] = []
            for row in rows:
                emb = row.get("embedding") if isinstance(row, dict) else None
                if not isinstance(emb, list):
                    raise ModelClientError("invalid embedding item")
                embeddings.append([float(v) for v in emb])
            return embeddings
        except httpx.HTTPError as exc:
            raise ModelClientError(f"embedding request failed: {exc.__class__.__name__}") from exc
        except (TypeError, ValueError) as exc:
            raise ModelClientError("embedding response parse failed") from exc

