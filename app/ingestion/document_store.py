from __future__ import annotations

from pathlib import Path

from app.ingestion.html_parser import parse_html_document
from app.models import Document
from app.search.keyword_search import KeywordSearchEngine, SearchHit


class DocumentStore:
    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self.search_engine = KeywordSearchEngine()
        self.load_warnings: list[str] = []

    def add_document(self, doc_id: str, html: str, fname: str | None = None, rebuild: bool = True) -> Document:
        document = parse_html_document(doc_id=doc_id, html=html, fname=fname)
        self._documents[doc_id] = document
        if rebuild:
            self.rebuild_index()
        return document

    def get_document(self, doc_id: str) -> Document | None:
        return self._documents.get(doc_id)

    def list_documents(self) -> list[Document]:
        return [self._documents[k] for k in sorted(self._documents.keys())]

    def rebuild_index(self) -> None:
        self.search_engine.rebuild(self.list_documents())

    def search(self, query: str) -> list[SearchHit]:
        return self.search_engine.search(query)

    def load_from_data_dir(self, data_dir: str | Path) -> None:
        self.load_warnings.clear()
        path = Path(data_dir)
        if not path.exists():
            self.load_warnings.append(f"data_dir_not_found={path}")
            self.rebuild_index()
            return

        for html_file in sorted(path.glob("*.html")):
            doc_id = html_file.stem
            try:
                raw_html = html_file.read_text(encoding="utf-8")
                self.add_document(doc_id=doc_id, html=raw_html, fname=html_file.name, rebuild=False)
            except Exception as exc:
                self.load_warnings.append(f"failed_to_load={html_file.name}:{type(exc).__name__}")
        self.rebuild_index()

