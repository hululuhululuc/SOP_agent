from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.agent.prompts import ANSWER_SYSTEM_PROMPT, ANSWER_USER_PROMPT
from app.agent.schemas import AgentChatResponse, CandidateFile, ToolCall, UsedFile
from app.agent.tools import ReadFileTool, ReadFileToolError
from app.config import Settings
from app.ingestion.document_store import DocumentStore
from app.ingestion.html_parser import parse_html_document
from app.llm.model_client import ModelClient, ModelClientError
from app.models import Document, SemanticPreselectDocument
from app.search.semantic_search import SemanticSearchService


@dataclass(slots=True)
class SessionStore:
    max_turns: int = 10
    _sessions: dict[str, list[dict[str, str]]] = field(default_factory=dict, init=False)

    def ensure_session(self, session_id: str | None) -> str:
        sid = session_id or str(uuid.uuid4())
        self._sessions.setdefault(sid, [])
        return sid

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        rows = self._sessions.setdefault(session_id, [])
        rows.append({"role": role, "content": content})
        self._sessions[session_id] = rows[-(self.max_turns * 2) :]


class OnCallAgentService:
    def __init__(
        self,
        *,
        settings: Settings,
        model_client: ModelClient,
        store: DocumentStore,
        semantic_service: SemanticSearchService,
        data_dir: Path,
    ) -> None:
        self.settings = settings
        self.model_client = model_client
        self.store = store
        self.semantic_service = semantic_service
        self.data_dir = data_dir
        self.read_tool = ReadFileTool(data_dir=data_dir)
        self.sessions = SessionStore(max_turns=10)

    @property
    def configured(self) -> bool:
        return self.model_client.configured

    def _query_terms(self, message: str) -> list[str]:
        terms = set(re.findall(r"[a-z0-9_+\-]{2,}", message.casefold()))
        zh_spans = re.findall(r"[\u4e00-\u9fff]+", message)
        for span in zh_spans:
            if len(span) >= 2:
                terms.add(span)
            for n in (2, 3):
                if len(span) < n:
                    continue
                for i in range(0, len(span) - n + 1):
                    terms.add(span[i : i + n])
        return sorted(t for t in terms if t)

    def _doc_map(self) -> dict[str, Document]:
        return {d.id: d for d in self.store.list_documents()}

    def _keyword_candidates(self, message: str, top_k: int) -> list[CandidateFile]:
        terms = self._query_terms(message)
        rows: list[tuple[float, Document]] = []
        for doc in self.store.list_documents():
            title = doc.title.casefold()
            scope = str(doc.metadata.get("scope", "")).casefold()
            clean = doc.clean_text.casefold()
            score = 0.0
            for t in terms:
                score += title.count(t) * 4.0
                score += scope.count(t) * 2.0
                score += clean.count(t) * 0.2
            if score > 0:
                rows.append((score, doc))

        rows.sort(key=lambda x: (-x[0], x[1].id))
        out: list[CandidateFile] = []
        for score, doc in rows[:top_k]:
            out.append(
                CandidateFile(
                    fname=doc.fname or f"{doc.id}.html",
                    doc_id=doc.id,
                    title=doc.title,
                    score=float(score),
                    reason="keyword ranking",
                    snippet=doc.clean_text[:180] + ("..." if len(doc.clean_text) > 180 else ""),
                    matched_chunks=[],
                )
            )
        return out

    def _semantic_candidates(self, message: str, top_k: int) -> list[CandidateFile]:
        self.semantic_service.ensure_ready(self.store.list_documents())
        docs: list[SemanticPreselectDocument] = self.semantic_service.preselect_documents(message, top_k=top_k)
        rows: list[CandidateFile] = []
        for d in docs:
            rows.append(
                CandidateFile(
                    fname=d.fname or f"{d.doc_id}.html",
                    doc_id=d.doc_id,
                    title=d.title,
                    score=float(d.score),
                    reason="semantic preselection",
                    snippet=d.snippet,
                    matched_chunks=[c.chunk_id for c in d.matched_chunks],
                )
            )
        return rows

    def preselect_candidates(self, message: str) -> list[CandidateFile]:
        top_k = min(8, max(5, self.settings.agent_max_read_files + 3))
        keyword = self._keyword_candidates(message, top_k=top_k)
        try:
            if not self.semantic_service.configured:
                return keyword
            semantic = self._semantic_candidates(message, top_k=top_k)
            by_fname: dict[str, CandidateFile] = {}
            rrf_scores: dict[str, float] = {}
            k_rrf = 30.0

            for rank, row in enumerate(keyword, start=1):
                rrf_scores[row.fname] = rrf_scores.get(row.fname, 0.0) + (1.0 / (k_rrf + rank))
                by_fname.setdefault(row.fname, row)

            for rank, row in enumerate(semantic, start=1):
                rrf_scores[row.fname] = rrf_scores.get(row.fname, 0.0) + (1.0 / (k_rrf + rank))
                if row.fname not in by_fname:
                    by_fname[row.fname] = row
                else:
                    old = by_fname[row.fname]
                    by_fname[row.fname] = CandidateFile(
                        fname=old.fname,
                        doc_id=old.doc_id,
                        title=old.title,
                        score=0.0,
                        reason="semantic+keyword",
                        snippet=row.snippet or old.snippet,
                        matched_chunks=row.matched_chunks or old.matched_chunks,
                    )

            fused: list[CandidateFile] = []
            for fname, base in by_fname.items():
                fused.append(
                    CandidateFile(
                        fname=base.fname,
                        doc_id=base.doc_id,
                        title=base.title,
                        score=rrf_scores.get(fname, 0.0),
                        reason=base.reason,
                        snippet=base.snippet,
                        matched_chunks=base.matched_chunks,
                    )
                )
            return sorted(fused, key=lambda x: (-x.score, x.fname))[:top_k]
        except Exception:
            return keyword

    def _lexical_overlap(self, text: str, terms: list[str]) -> float:
        if not terms:
            return 0.0
        low = text.casefold()
        hit = sum(1 for t in terms if t in low)
        return hit / float(len(terms))

    def _candidate_confidence(self, message: str, candidates: list[CandidateFile]) -> list[tuple[float, CandidateFile]]:
        terms = self._query_terms(message)
        doc_map = self._doc_map()
        if not candidates:
            return []

        semantic_scores = [c.score for c in candidates]
        s_min, s_max = min(semantic_scores), max(semantic_scores)

        def norm_sem(s: float) -> float:
            if s_max == s_min:
                return 1.0
            return (s - s_min) / (s_max - s_min)

        ranked: list[tuple[float, CandidateFile]] = []
        for c in candidates:
            doc = doc_map.get(c.doc_id)
            if not doc:
                continue
            text = " ".join([doc.title, str(doc.metadata.get("scope", "")), doc.clean_text[:3000]])
            kw_score = self._lexical_overlap(text, terms)
            chunk_score = 0.0
            if doc.chunks:
                chunk_score = max(
                    self._lexical_overlap(" ".join([ch.h2 or "", ch.h3 or "", ch.text]), terms)
                    for ch in doc.chunks[:30]
                )
            sem_score = norm_sem(c.score)
            confidence = 0.50 * sem_score + 0.30 * kw_score + 0.20 * chunk_score
            ranked.append((confidence, c))

        ranked.sort(key=lambda x: (-x[0], x[1].fname))
        return ranked

    def _target_read_count(self, confidences: list[float], max_keep: int) -> int:
        if not confidences:
            return 0
        if len(confidences) == 1 or max_keep <= 1:
            return 1

        top_conf = confidences[0]
        second_conf = confidences[1]
        third_conf = confidences[2] if len(confidences) > 2 else 0.0

        gap_12 = top_conf - second_conf
        gap_23 = second_conf - third_conf if len(confidences) > 2 else 1.0
        mean_top = sum(confidences[:max_keep]) / float(max_keep)
        spread = top_conf - mean_top

        uncertain = (top_conf < 0.55) or (gap_12 < 0.12) or (spread < 0.18)
        target = 1
        if uncertain:
            target = min(2, max_keep)
            if len(confidences) > 2 and gap_23 < 0.08:
                target = min(3, max_keep)
        return max(1, target)

    def plan_reads(self, message: str, candidates: list[CandidateFile]) -> dict[str, Any]:
        ranked = self._candidate_confidence(message, candidates)
        if not ranked:
            return {"need_read": False, "files_to_read": [], "reason": "no confident candidates"}

        confidences = [conf for conf, _ in ranked]
        top_conf = confidences[0]
        max_keep = min(3, self.settings.agent_max_read_files, len(ranked))

        cutoff = max(0.22, top_conf * 0.40)
        filtered = [c for conf, c in ranked if conf >= cutoff][:max_keep]

        target_reads = self._target_read_count(confidences, max_keep)
        selected: list[CandidateFile] = filtered
        if len(selected) < target_reads:
            selected = [c for _, c in ranked[:target_reads]]

        if not selected:
            selected = [ranked[0][1]]

        return {
            "need_read": True,
            "files_to_read": [c.fname for c in selected],
            "reason": "candidate confidence filtering + uncertainty-based read count",
            "confidence": [
                {"fname": c.fname, "doc_id": c.doc_id, "score": round(float(conf), 4)}
                for conf, c in ranked[:8]
            ],
        }

    def _chunk_relevance(self, chunk_text: str, terms: list[str], matched_hint: bool) -> float:
        base = self._lexical_overlap(chunk_text, terms)
        return base + (0.25 if matched_hint else 0.0)

    def _select_file_context(
        self,
        raw_html: str,
        fname: str,
        message: str,
        matched_chunk_ids: set[str],
    ) -> tuple[UsedFile, list[dict[str, Any]]]:
        doc = parse_html_document(doc_id=Path(fname).stem, html=raw_html, fname=fname)
        terms = self._query_terms(message)
        scored = []
        for chunk in doc.chunks:
            text = " ".join([chunk.h2 or "", chunk.h3 or "", chunk.text])
            score = self._chunk_relevance(text, terms, chunk.chunk_id in matched_chunk_ids)
            scored.append((score, chunk))

        scored.sort(key=lambda x: (-x[0], x[1].order))
        selected_chunks: list[dict[str, Any]] = []
        for score, chunk in scored[:6]:
            selected_chunks.append(
                {
                    "fname": fname,
                    "chunk_id": chunk.chunk_id,
                    "h2": chunk.h2,
                    "h3": chunk.h3,
                    "score": round(float(score), 4),
                    "text": chunk.text[:1200],
                }
            )
        return UsedFile(fname=fname, title=doc.title), selected_chunks

    def _fallback_answer(self, used_files: list[UsedFile]) -> str:
        refs = "\n".join(f"- {u.fname}: {u.title}" for u in used_files) if used_files else "- 无"
        return (
            "结论：已读取相关 SOP，但生成回答失败。\n\n"
            "处理步骤：\n"
            "1. 先按已读取文件中的相关场景执行排查与止血。\n"
            "2. 若影响核心链路或无法恢复，立即按升级流程处理。\n\n"
            f"参考文件：\n{refs}"
        )

    def generate_answer(
        self,
        *,
        message: str,
        tool_calls: list[ToolCall],
        selected_chunks: list[dict[str, Any]],
        used_files: list[UsedFile],
    ) -> str:
        try:
            return self.model_client.chat_completion(
                system_prompt=ANSWER_SYSTEM_PROMPT,
                user_prompt=ANSWER_USER_PROMPT.format(
                    message=message,
                    tool_calls_json=json.dumps([x.model_dump() for x in tool_calls], ensure_ascii=False),
                    context_json=json.dumps(selected_chunks[:24], ensure_ascii=False),
                ),
                temperature=0.2,
                max_tokens=800,
            )
        except ModelClientError:
            return self._fallback_answer(used_files)

    def chat(self, *, message: str, session_id: str | None, debug: bool) -> AgentChatResponse:
        sid = self.sessions.ensure_session(session_id)
        if not self.configured:
            raise ModelClientError("Agent model API is not configured")

        candidates = self.preselect_candidates(message)
        planning = self.plan_reads(message, candidates)
        files_to_read = planning.get("files_to_read", []) if isinstance(planning, dict) else []

        tool_calls: list[ToolCall] = []
        used_files: list[UsedFile] = []
        selected_chunks: list[dict[str, Any]] = []

        cand_by_fname = {c.fname: c for c in candidates}
        for fname in files_to_read[: self.settings.agent_max_read_files]:
            try:
                raw = self.read_tool.read_file(fname)
                hint_candidate = cand_by_fname.get(fname)
                hints = set(hint_candidate.matched_chunks) if hint_candidate else set()
                used, chunks = self._select_file_context(raw, fname, message, hints)
                tool_calls.append(
                    ToolCall(
                        tool="readFile",
                        args={"fname": fname},
                        status="success",
                        preview=f"read {fname}, title={used.title}",
                    )
                )
                used_files.append(used)
                selected_chunks.extend(chunks)
            except ReadFileToolError as exc:
                tool_calls.append(
                    ToolCall(
                        tool="readFile",
                        args={"fname": fname},
                        status="failed",
                        preview=str(exc),
                    )
                )

        if not used_files:
            answer = "未能成功读取任何 SOP 文件，请重试或明确问题范围。"
        else:
            answer = self.generate_answer(
                message=message,
                tool_calls=tool_calls,
                selected_chunks=selected_chunks,
                used_files=used_files,
            )

        self.sessions.add_turn(sid, "user", message)
        self.sessions.add_turn(sid, "assistant", answer)

        payload = AgentChatResponse(
            session_id=sid,
            message=message,
            answer=answer,
            tool_calls=tool_calls,
            used_files=used_files,
        )
        if debug or self.settings.agent_debug:
            payload.retrieval_candidates = [asdict(c) for c in candidates]
            payload.planning = planning if isinstance(planning, dict) else None
            payload.selected_chunks = selected_chunks[:24]
        return payload
