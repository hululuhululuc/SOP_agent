from __future__ import annotations

import html as html_lib
import re
import unicodedata
from typing import Iterable

from bs4 import BeautifulSoup
from bs4.element import NavigableString, Tag

from app.models import Document, DocumentChunk

_BLOCK_TAGS = {
    "p",
    "li",
    "td",
    "th",
    "blockquote",
    "pre",
    "code",
}


def normalize_text(text: str) -> str:
    text = html_lib.unescape(text or "")
    text = text.replace("：", "__FW_COLON__")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("__FW_COLON__", "：")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def heading_own_text(tag: Tag) -> str:
    direct_parts = []
    for child in tag.contents:
        if isinstance(child, NavigableString):
            part = normalize_text(str(child))
            if part:
                direct_parts.append(part)
    if direct_parts:
        return normalize_text(" ".join(direct_parts))
    for child in tag.children:
        if isinstance(child, Tag) and child.name in {"span", "strong", "em", "a", "small"}:
            part = normalize_text(child.get_text(" ", strip=True))
            if part:
                direct_parts.append(part)
    if direct_parts:
        return normalize_text(" ".join(direct_parts))
    return normalize_text(tag.get_text(" ", strip=True))


def _extract_metadata(soup: BeautifulSoup, title: str) -> dict[str, str | None]:
    body_text = normalize_text((soup.body or soup).get_text(" ", strip=True))

    def capture(patterns: Iterable[str]) -> str | None:
        for p in patterns:
            m = re.search(p, body_text, flags=re.IGNORECASE)
            if m:
                return normalize_text(m.group(1))
        return None

    scope = capture(
        [
            r"(?:适用范围|scope)\s*[:：]\s*([^|。]+)",
            r"(?:閫傜敤鑼冨洿)\s*[:：]\s*([^|。]+)",
        ]
    )
    department = None
    if scope:
        m = re.search(r"(.{1,40}?(?:团队|小组|部门|组))", scope)
        if m:
            department = normalize_text(m.group(1))
    if not department and "On-Call" in title:
        department = normalize_text(title.split("On-Call", maxsplit=1)[0]) or None

    return {
        "doc_no": capture([r"(?:文档编号|doc(?:ument)?\s*no)\s*[:：]\s*([A-Za-z0-9\-]+)"]),
        "version": capture([r"(?:版本|version)\s*[:：]\s*([A-Za-z0-9._\-]+)"]),
        "updated_at": capture([r"(?:最后更新|updated(?:_at)?)\s*[:：]\s*([0-9]{4}[-/][0-9]{2}[-/][0-9]{2})"]),
        "scope": scope,
        "department": department,
    }


def _choose_content_root(soup: BeautifulSoup) -> tuple[Tag, bool]:
    candidates: list[tuple[str, Tag | None]] = [
        ("main", soup.find("main")),
        ("article.sop-document", soup.select_one("article.sop-document")),
        ("article.main-content", soup.select_one("article.main-content")),
        ("article", soup.find("article")),
        ("body", soup.body),
    ]
    for name, node in candidates:
        if node is not None:
            return node, name != "main"
    return soup, True


def _is_malformed_html_possible(raw_html: str) -> bool:
    lowered = raw_html.lower()
    for tag in ("h1", "h2", "h3", "p", "main", "article"):
        open_count = lowered.count(f"<{tag}")
        close_count = lowered.count(f"</{tag}>")
        if open_count > close_count:
            return True
    return False


def _chunk_from_state(
    *,
    chunks: list[DocumentChunk],
    doc_id: str,
    fname: str | None,
    title: str,
    order: int,
    h2: str | None,
    h3: str | None,
    texts: list[str],
) -> int:
    merged = normalize_text(" ".join(t for t in texts if t))
    if not merged:
        return order
    chunk_type = "h3_scene" if h3 else ("h2_section" if h2 else "document")
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}::chunk-{order:03d}",
            doc_id=doc_id,
            fname=fname,
            title=title,
            h2=h2,
            h3=h3,
            text=merged,
            chunk_type=chunk_type,
            order=order,
        )
    )
    return order + 1


def parse_html_document(doc_id: str, html: str, fname: str | None = None) -> Document:
    warnings: list[str] = []
    soup = BeautifulSoup(html, "lxml")

    removed_script = len(soup.find_all("script"))
    removed_style = len(soup.find_all("style"))
    warnings.append(f"removed_script_count={removed_script}")
    warnings.append(f"removed_style_count={removed_style}")

    for t in soup.find_all(["script", "style", "noscript", "template"]):
        t.decompose()

    h1 = soup.find("h1")
    title_tag = soup.find("title")
    title = normalize_text(heading_own_text(h1)) if h1 else ""
    if not title and title_tag:
        title = normalize_text(title_tag.get_text(" ", strip=True))
    if not title:
        title = doc_id
        warnings.append("missing_title")

    metadata = _extract_metadata(soup, title)
    content_root, used_fallback = _choose_content_root(soup)
    if used_fallback:
        warnings.append("missing_main_fallback_used")

    chunks: list[DocumentChunk] = []
    order = 0
    current_h2: str | None = None
    current_h3: str | None = None
    buffer: list[str] = []

    for tag in content_root.find_all(["h2", "h3", *sorted(_BLOCK_TAGS)]):
        if tag.name == "h2":
            order = _chunk_from_state(
                chunks=chunks,
                doc_id=doc_id,
                fname=fname,
                title=title,
                order=order,
                h2=current_h2,
                h3=current_h3,
                texts=buffer,
            )
            current_h2 = heading_own_text(tag) or normalize_text(tag.get_text(" ", strip=True))
            current_h3 = None
            buffer = []
            continue
        if tag.name == "h3":
            order = _chunk_from_state(
                chunks=chunks,
                doc_id=doc_id,
                fname=fname,
                title=title,
                order=order,
                h2=current_h2,
                h3=current_h3,
                texts=buffer,
            )
            current_h3 = heading_own_text(tag) or normalize_text(tag.get_text(" ", strip=True))
            buffer = []
            continue

        if tag.find(["h2", "h3"]) is not None:
            continue
        text = normalize_text(tag.get_text(" ", strip=True))
        if text and (current_h2 is not None or current_h3 is not None):
            buffer.append(text)

    order = _chunk_from_state(
        chunks=chunks,
        doc_id=doc_id,
        fname=fname,
        title=title,
        order=order,
        h2=current_h2,
        h3=current_h3,
        texts=buffer,
    )

    if not chunks:
        clean_section_text = normalize_text(content_root.get_text(" ", strip=True))
        if clean_section_text:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::chunk-000",
                    doc_id=doc_id,
                    fname=fname,
                    title=title,
                    h2=None,
                    h3=None,
                    text=clean_section_text,
                    chunk_type="document",
                    order=0,
                )
            )

    if len(content_root.find_all("h2")) < 2:
        warnings.append("too_few_h2_sections")
    if _is_malformed_html_possible(html):
        warnings.append("malformed_html_possible")

    clean_text = normalize_text((soup.body or soup).get_text(" ", strip=True))

    return Document(
        id=doc_id,
        fname=fname,
        title=title,
        raw_html=html,
        clean_text=clean_text,
        metadata=metadata,
        chunks=chunks,
        warnings=warnings,
    )
