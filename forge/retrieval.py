from __future__ import annotations

import csv
import json
import logging
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from forge.errors import ForgeError
from forge.textutil import file_sha256, normalize_space, reflow_pdf_text, sha256_text, slug, tokenize

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".csv"}
_MODEL_LOCK = threading.Lock()
_MODEL: dict[str, object] = {}


@dataclass
class Chunk:
    chunk_id: str
    document: str
    text: str
    page: int | None = None
    row: int | None = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document": self.document,
            "text": self.text,
            "page": self.page,
            "row": self.row,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            document=data["document"],
            text=data["text"],
            page=data.get("page"),
            row=data.get("row"),
        )


@dataclass
class ParsedDocument:
    name: str
    path: str
    doc_type: str
    text: str
    chunks: list[Chunk] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    page_count: int | None = None
    row_count: int | None = None

    @property
    def summary(self) -> str:
        compact = normalize_space(self.text.replace("\n", " "))
        return compact[:400]


def load_folder(folder: Path) -> list[ParsedDocument]:
    path = Path(folder)
    if not path.is_dir():
        raise ForgeError(f"Document folder does not exist: {path}")
    files = [
        item
        for item in sorted(path.iterdir())
        if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES and not item.name.startswith(".")
    ]
    if not files:
        raise ForgeError(f"No PDF, CSV, TXT, or Markdown documents found in {path}")
    return [parse_document(item) for item in files]


def parse_document(path: Path) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".csv":
        return _parse_csv(path)
    if suffix in {".txt", ".md", ".markdown"}:
        return _parse_text(path)
    raise ForgeError(f"Unsupported document type: {path.name}")


def _parse_pdf(path: Path) -> ParsedDocument:
    import pymupdf

    document = pymupdf.open(path)
    pages: list[str] = []
    try:
        for index, page in enumerate(document, start=1):
            raw = page.get_text("text") or ""
            pages.append(reflow_pdf_text(raw))
    finally:
        document.close()
    text = "\n\n".join(page for page in pages if page.strip())
    return ParsedDocument(
        name=path.name,
        path=str(path),
        doc_type="pdf",
        text=normalize_space(text),
        page_count=len(pages),
    )


def _parse_text(path: Path) -> ParsedDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    return ParsedDocument(
        name=path.name,
        path=str(path),
        doc_type="markdown" if path.suffix.lower() in {".md", ".markdown"} else "txt",
        text=normalize_space(text),
        page_count=None,
    )


def render_csv_row(row: dict[str, str]) -> str:
    sku = row.get("sku") or row.get("SKU") or ""
    name = row.get("name") or row.get("Name") or ""
    if sku and "unit_price_usd" in row:
        return (
            f"SKU {sku} is {name} in category {row.get('category', '')} "
            f"with unit price {row.get('unit_price_usd', '')} USD "
            f"from supplier {row.get('supplier_id', '')}, "
            f"lead time {row.get('lead_time_days', '')} days, "
            f"minimum order quantity {row.get('min_order_qty', '')}, "
            f"stock port {row.get('stock_port', '')}, "
            f"safety critical {row.get('safety_critical', '')}."
        )
    parts = [f"{key} {value}" for key, value in row.items() if str(value).strip()]
    return " | ".join(parts)


def _parse_csv(path: Path) -> ParsedDocument:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        stored_rows: list[dict] = []
        sentences: list[str] = []
        for offset, row in enumerate(reader, start=2):
            clean = {key: (value or "").strip() for key, value in row.items() if key}
            if not any(clean.values()):
                continue
            sentence = render_csv_row(clean)
            stored_rows.append({"line": offset, "values": clean, "text": sentence})
            sentences.append(sentence)
    table = {"document": path.name, "columns": columns, "rows": stored_rows}
    return ParsedDocument(
        name=path.name,
        path=str(path),
        doc_type="csv",
        text="\n".join(sentences),
        tables=[table],
        row_count=len(stored_rows),
    )


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    body = text.strip()
    if not body:
        return []
    if len(body) <= size:
        return [body]
    parts: list[str] = []
    start = 0
    while start < len(body):
        end = min(len(body), start + size)
        if end < len(body):
            split = body.rfind("\n", start + size // 2, end)
            if split == -1:
                split = body.rfind(" ", start + size // 2, end)
            if split > start:
                end = split
        piece = body[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(body):
            break
        start = max(end - overlap, start + 1)
    return parts


def chunk_document(document: ParsedDocument, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    if document.doc_type == "csv":
        for table in document.tables:
            for row in table["rows"]:
                chunks.append(
                    Chunk(
                        chunk_id=f"{slug(document.name)}-r{row['line']}",
                        document=document.name,
                        text=row["text"],
                        row=row["line"],
                    )
                )
        return chunks
    if document.doc_type == "pdf":
        pages = _split_pdf_pages(document) if document.page_count and document.path else [document.text]
        for page_number, page_text in enumerate(pages, start=1):
            for index, piece in enumerate(chunk_text(page_text, size, overlap)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{slug(document.name)}-p{page_number}-c{index}",
                        document=document.name,
                        text=piece,
                        page=page_number,
                    )
                )
        return chunks
    for index, piece in enumerate(chunk_text(document.text, size, overlap)):
        chunks.append(
            Chunk(
                chunk_id=f"{slug(document.name)}-c{index}",
                document=document.name,
                text=piece,
            )
        )
    return chunks


def _split_pdf_pages(document: ParsedDocument) -> list[str]:
    """Rebuild page texts from the original file so chunk page numbers stay accurate."""
    import pymupdf

    pages: list[str] = []
    opened = pymupdf.open(document.path)
    try:
        for page in opened:
            pages.append(reflow_pdf_text(page.get_text("text") or ""))
    finally:
        opened.close()
    return pages


class HashEmbedder:
    """Deterministic bag-of-tokens embedder for offline tests. Not a demonstration embedder."""

    name = "hash-v1"
    dimension = 64

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for index, text in enumerate(texts):
            for token in tokenize(text):
                bucket = int(hashlib_token(token), 16) % self.dimension
                vectors[index, bucket] += 1.0
        return _normalize(vectors)


def hashlib_token(token: str) -> str:
    import hashlib

    return hashlib.md5(token.encode("utf-8")).hexdigest()


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        self.name = model_name
        self._model = _load_sentence_transformer(model_name)
        dimension = getattr(self._model, "get_embedding_dimension", None)
        if dimension is None:
            dimension = self._model.get_sentence_embedding_dimension
        self.dimension = int(dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)


def _load_sentence_transformer(model_name: str):
    with _MODEL_LOCK:
        cached = _MODEL.get(model_name)
        if cached is not None:
            return cached
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ForgeError(
                "sentence-transformers is not installed. Install the requirements and retry."
            ) from exc
        logger.info("Loading embedding model %s", model_name)
        model = SentenceTransformer(model_name)
        _MODEL[model_name] = model
        return model


def _normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


class EmbeddingCache:
    def __init__(self, path: Path, model_name: str) -> None:
        self.path = path
        self.model_name = model_name
        self._vectors: dict[str, np.ndarray] = {}
        if path.is_file():
            try:
                data = np.load(path, allow_pickle=False)
                hashes = data["hashes"].tolist()
                matrix = data["vectors"]
                self._vectors = {str(key): matrix[index] for index, key in enumerate(hashes)}
            except (OSError, ValueError, KeyError):
                self._vectors = {}

    def get(self, text: str) -> np.ndarray | None:
        return self._vectors.get(self._key(text))

    def put(self, text: str, vector: np.ndarray) -> None:
        self._vectors[self._key(text)] = vector.astype(np.float32)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        hashes = list(self._vectors)
        if not hashes:
            return
        matrix = np.vstack([self._vectors[key] for key in hashes])
        np.savez(self.path, hashes=np.array(hashes), vectors=matrix)

    def _key(self, text: str) -> str:
        return sha256_text(self.model_name + "\n" + text)


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [tokenize(text) for text in texts]
        self.k1 = k1
        self.b = b
        self.avgdl = sum(len(doc) for doc in self.docs) / max(len(self.docs), 1)
        counts: dict[str, int] = {}
        for doc in self.docs:
            for token in set(doc):
                counts[token] = counts.get(token, 0) + 1
        total = len(self.docs)
        self.idf = {
            token: math.log(1 + (total - freq + 0.5) / (freq + 0.5)) for token, freq in counts.items()
        }

    def scores(self, query: str) -> list[float]:
        tokens = tokenize(query)
        scored: list[float] = []
        for doc in self.docs:
            frequency: dict[str, int] = {}
            for token in doc:
                frequency[token] = frequency.get(token, 0) + 1
            length = len(doc) or 1
            score = 0.0
            for token in tokens:
                if token not in frequency:
                    continue
                numerator = frequency[token] * (self.k1 + 1)
                denominator = frequency[token] + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                score += self.idf.get(token, 0.0) * numerator / denominator
            scored.append(score)
        return scored


@dataclass
class KnowledgeIndex:
    chunks: list[Chunk]
    tables: list[dict]
    documents: dict[str, str]
    embedding_model: str
    dimension: int
    chunk_size: int
    chunk_overlap: int
    doc_hashes: dict[str, str]
    vectors: np.ndarray
    embedder: object

    def search(
        self,
        query: str,
        *,
        top_k: int,
        threshold: float,
        strategy: str,
    ) -> list[dict]:
        if not self.chunks:
            return []
        semantic = self._semantic_scores(query)
        keyword = BM25([chunk.text for chunk in self.chunks]).scores(query)
        keyword_norm = _minmax(keyword)
        ranked: list[tuple[float, int]] = []
        for index, chunk in enumerate(self.chunks):
            semantic_score = float(semantic[index])
            keyword_score = float(keyword_norm[index])
            if strategy == "keyword":
                combined = keyword_score
                keep = keyword_score > 0
            elif strategy == "semantic":
                combined = semantic_score
                keep = semantic_score >= threshold
            else:
                combined = 0.65 * semantic_score + 0.35 * keyword_score
                keep = semantic_score >= threshold or keyword_score >= 0.55
            if keep:
                ranked.append((combined, index))
        ranked.sort(key=lambda item: item[0], reverse=True)
        results = []
        for score, index in ranked[:top_k]:
            chunk = self.chunks[index]
            results.append(
                {
                    "score": round(score, 4),
                    "semantic": round(float(semantic[index]), 4),
                    "keyword": round(float(keyword_norm[index]), 4),
                    **chunk.to_dict(),
                }
            )
        return results

    def _semantic_scores(self, query: str) -> np.ndarray:
        query_vector = self.embedder.encode([query])
        if self.vectors.size == 0:
            return np.zeros(len(self.chunks), dtype=np.float32)
        return np.dot(self.vectors, query_vector[0]).astype(np.float32)

    def save(self, folder: Path) -> None:
        import faiss

        folder.mkdir(parents=True, exist_ok=True)
        index = faiss.IndexFlatIP(self.dimension)
        if len(self.chunks):
            index.add(np.ascontiguousarray(self.vectors))
        faiss.write_index(index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(
            json.dumps([chunk.to_dict() for chunk in self.chunks], indent=2),
            encoding="utf-8",
        )
        (folder / "documents.json").write_text(
            json.dumps(self.documents, indent=2),
            encoding="utf-8",
        )
        (folder / "tables.json").write_text(json.dumps(self.tables, indent=2), encoding="utf-8")
        manifest = {
            "embedding_model": self.embedding_model,
            "dimension": self.dimension,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "doc_hashes": self.doc_hashes,
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def corpus_hashes(documents: list[ParsedDocument]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for document in documents:
        path = Path(document.path)
        hashes[document.name] = file_sha256(path) if path.is_file() else sha256_text(document.text)
    return hashes


def corpus_signature(documents: list[ParsedDocument]) -> str:
    digest_input = []
    for name, digest in sorted(corpus_hashes(documents).items()):
        digest_input.append(f"{name}:{digest}")
    return sha256_text("\n".join(digest_input))


def get_or_build_index(
    documents: list[ParsedDocument],
    *,
    chunk_size: int,
    chunk_overlap: int,
    embedder,
    index_dir: Path,
    cache_dir: Path | None = None,
) -> KnowledgeIndex:
    hashes = corpus_hashes(documents)
    manifest_path = index_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("embedding_model") == embedder.name
            and manifest.get("chunk_size") == chunk_size
            and manifest.get("chunk_overlap") == chunk_overlap
            and manifest.get("doc_hashes") == hashes
        ):
            loaded = _load_index(index_dir, embedder)
            if loaded is not None:
                return loaded
    built = _build_index(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedder=embedder,
        cache_dir=cache_dir,
        doc_hashes=hashes,
    )
    built.save(index_dir)
    return built


def _load_index(folder: Path, embedder) -> KnowledgeIndex | None:
    import faiss

    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(item) for item in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        index = faiss.read_index(str(folder / "index.faiss"))
        if index.ntotal != len(chunks):
            return None
        vectors = np.zeros((len(chunks), index.d), dtype=np.float32)
        if len(chunks):
            vectors = index.reconstruct_n(0, len(chunks))
        return KnowledgeIndex(
            chunks=chunks,
            tables=json.loads((folder / "tables.json").read_text(encoding="utf-8")),
            documents=json.loads((folder / "documents.json").read_text(encoding="utf-8")),
            embedding_model=manifest["embedding_model"],
            dimension=int(manifest["dimension"]),
            chunk_size=int(manifest["chunk_size"]),
            chunk_overlap=int(manifest["chunk_overlap"]),
            doc_hashes=manifest["doc_hashes"],
            vectors=np.asarray(vectors, dtype=np.float32),
            embedder=embedder,
        )
    except (OSError, KeyError, ValueError, RuntimeError):
        return None


def _build_index(
    documents: list[ParsedDocument],
    *,
    chunk_size: int,
    chunk_overlap: int,
    embedder,
    cache_dir: Path | None,
    doc_hashes: dict[str, str],
) -> KnowledgeIndex:
    chunks: list[Chunk] = []
    tables: list[dict] = []
    texts: dict[str, str] = {}
    for document in documents:
        document.chunks = chunk_document(document, chunk_size, chunk_overlap)
        chunks.extend(document.chunks)
        tables.extend(document.tables)
        texts[document.name] = document.text
    cache = None
    if cache_dir is not None:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", embedder.name)
        cache = EmbeddingCache(cache_dir / f"embeddings-{safe_name}.npz", embedder.name)
    vectors = _embed_chunks(chunks, embedder, cache)
    if cache is not None:
        cache.save()
    return KnowledgeIndex(
        chunks=chunks,
        tables=tables,
        documents=texts,
        embedding_model=embedder.name,
        dimension=int(embedder.dimension),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        doc_hashes=doc_hashes,
        vectors=vectors,
        embedder=embedder,
    )


def _embed_chunks(chunks: list[Chunk], embedder, cache: EmbeddingCache | None) -> np.ndarray:
    if not chunks:
        return np.zeros((0, embedder.dimension), dtype=np.float32)
    missing: list[str] = []
    missing_at: list[int] = []
    vectors = np.zeros((len(chunks), embedder.dimension), dtype=np.float32)
    for index, chunk in enumerate(chunks):
        cached = cache.get(chunk.text) if cache else None
        if cached is None or cached.shape != (embedder.dimension,):
            missing.append(chunk.text)
            missing_at.append(index)
        else:
            vectors[index] = cached
    if missing:
        encoded = _normalize(np.asarray(embedder.encode(missing), dtype=np.float32))
        for row, index in enumerate(missing_at):
            vectors[index] = encoded[row]
            if cache:
                cache.put(chunks[index].text, encoded[row])
    return _normalize(vectors)


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]
