from __future__ import annotations

import hashlib
import re
from pathlib import Path

STOPWORDS = {
    "the", "a", "an", "of", "to", "for", "and", "or", "each", "year", "that",
    "this", "these", "those", "with", "from", "into", "onto", "than", "then",
    "also", "after", "before", "within", "under", "over", "are", "is", "be",
    "by", "per", "as", "at", "in", "on", "their", "its", "may", "must", "will",
    "can", "not", "during", "when", "only", "all", "any", "employees", "employee",
    "receive", "company", "staff", "every", "one", "has", "have", "been", "was",
    "were", "which", "who", "whom", "what", "how", "does", "do", "did", "about",
    "according", "following", "requirement", "specified", "regarding", "using",
    "document", "documents", "policy", "state", "states", "each",
}


def normalize_space(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def contains(haystack: str, needle: str) -> bool:
    if not needle or not haystack:
        return False
    return normalize_match(needle) in normalize_match(haystack)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def content_words(text: str) -> list[str]:
    return [word for word in tokenize(text) if word not in STOPWORDS and len(word) > 2 and not word.isdigit()]


def jaccard(left: str, right: str) -> float:
    a, b = set(content_words(left)), set(content_words(right))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(name: str) -> str:
    stem = Path(name).stem.lower()
    slug_text = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return slug_text or "doc"


def reflow_pdf_text(text: str) -> str:
    """Join wrapped PDF lines back into sentences."""
    paragraphs: list[str] = []
    buffer: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if buffer:
                paragraphs.append(" ".join(buffer))
                buffer = []
            continue
        buffer.append(line)
        if line.endswith((".", "?", "!")):
            paragraphs.append(" ".join(buffer))
            buffer = []
    if buffer:
        paragraphs.append(" ".join(buffer))
    return "\n".join(paragraphs)


def iter_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for part in re.split(r"\n+|(?<=[.!?])\s+", text):
        sentence = normalize_space(part)
        if len(sentence) >= 40:
            sentences.append(sentence)
    return sentences


def corpus_has_term(corpus: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", corpus, flags=re.I) is not None
