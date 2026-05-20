from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse

from app.agent.oncall_agent import OnCallAgentService
from app.agent.schemas import AgentChatRequest, AgentChatResponse
from app.config import Settings, get_settings
from app.ingestion.document_store import DocumentStore
from app.llm.model_client import ModelClient, ModelClientError, OpenAICompatibleModelClient
from app.models import (
    AddDocumentRequest,
    AddDocumentResponse,
    SearchResponse,
    SearchResultItem,
    SemanticSearchResponse,
)
from app.search.semantic_search import SemanticSearchService
from app.web.pages import render_v1_page, render_v2_page, render_v3_page


def _default_data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def resolve_query_param(request: Request, q: str | None) -> str:
    if q is None:
        return ""
    if q != "":
        return q

    raw_query = request.url.query or ""
    if "q=&" in raw_query or raw_query.startswith("q=&"):
        return "&"
    return ""


def create_app(
    *,
    settings_override: Settings | None = None,
    model_client_override: ModelClient | None = None,
) -> FastAPI:
    app = FastAPI(title="On-Call Assistant")
    settings = settings_override or get_settings()
    store = DocumentStore()
    model_client = model_client_override or OpenAICompatibleModelClient(
        api_key=settings.model_api_key,
        api_base=settings.model_api_base,
        chat_model_name=settings.chat_model,
        embedding_model_name=settings.embedding_model,
        timeout_seconds=settings.model_timeout_seconds,
    )
    semantic_service = SemanticSearchService(model_client=model_client, settings=settings)
    app.state.store = store
    app.state.semantic_service = semantic_service
    app.state.settings = settings
    app.state.agent_service = None

    @app.on_event("startup")
    def _load_data() -> None:
        data_dir = Path(os.getenv("ONCALL_DATA_DIR", str(_default_data_dir())))
        store.load_from_data_dir(data_dir)
        app.state.data_dir = data_dir
        app.state.agent_service = OnCallAgentService(
            settings=settings,
            model_client=model_client,
            store=store,
            semantic_service=semantic_service,
            data_dir=data_dir,
        )

    @app.get("/v1", response_class=HTMLResponse)
    def v1_page() -> HTMLResponse:
        return HTMLResponse(render_v1_page())

    @app.get("/v1/search", response_model=SearchResponse)
    def v1_search(request: Request, q: str | None = Query(default=None)) -> SearchResponse:
        query = resolve_query_param(request, q)
        if not query:
            return SearchResponse(query=query, results=[])

        hits = store.search(query)
        return SearchResponse(
            query=query,
            results=[
                SearchResultItem(id=h.id, title=h.title, snippet=h.snippet, score=h.score)
                for h in hits
            ],
        )

    @app.post("/v1/documents", response_model=AddDocumentResponse, status_code=status.HTTP_201_CREATED)
    def add_document(payload: AddDocumentRequest) -> AddDocumentResponse:
        doc = store.add_document(doc_id=payload.id, html=payload.html, fname=None, rebuild=True)
        app.state.semantic_service.mark_dirty()
        return AddDocumentResponse(id=doc.id, title=doc.title)

    @app.get("/v2", response_class=HTMLResponse)
    def v2_page() -> HTMLResponse:
        return HTMLResponse(render_v2_page())

    @app.get("/v2/search", response_model=SemanticSearchResponse)
    def v2_search(
        request: Request,
        q: str | None = Query(default=None),
        debug: bool = Query(default=False),
    ) -> SemanticSearchResponse:
        query = resolve_query_param(request, q)
        if not query:
            return SemanticSearchResponse(query="", results=[])

        semantic = app.state.semantic_service
        if not semantic.configured:
            raise HTTPException(status_code=503, detail="Semantic search model API is not configured")
        try:
            semantic.ensure_ready(store.list_documents())
            payload = semantic.search(query, debug=debug or settings.semantic_debug)
            return SemanticSearchResponse(
                query=payload["query"],
                results=[SearchResultItem(**row) for row in payload.get("results", [])],
                debug=payload.get("debug"),
            )
        except ModelClientError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Semantic index build/search failed: {type(exc).__name__}") from exc

    @app.get("/v3", response_class=HTMLResponse)
    def v3_page() -> HTMLResponse:
        return HTMLResponse(render_v3_page())

    @app.post("/v3/chat", response_model=AgentChatResponse)
    def v3_chat(payload: AgentChatRequest) -> AgentChatResponse:
        message = (payload.message or "").strip()
        if not message:
            raise HTTPException(status_code=400, detail="message is required")
        agent: OnCallAgentService = app.state.agent_service
        if agent is None:
            raise HTTPException(status_code=503, detail="Agent service is not initialized")
        if not agent.configured:
            raise HTTPException(status_code=503, detail="Agent model API is not configured")
        try:
            return agent.chat(message=message, session_id=payload.session_id, debug=payload.debug)
        except ModelClientError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {type(exc).__name__}") from exc

    return app


app = create_app()
