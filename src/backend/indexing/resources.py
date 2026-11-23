"""Load one CPU embedding model and share one persistent document vector index."""

from functools import lru_cache
from threading import Lock

from langchain_core.embeddings import Embeddings

from src.backend.constants import VECTOR_DB_PERSIST_DIR
from src.backend.indexing.vectors import DocumentVectorIndex


class LazyCPUEmbeddingModel(Embeddings):
    """Load MiniLM only when an indexing/retrieval operation actually needs embeddings.

    Startup can open Chroma and serve model/setup APIs without network downloads.
    The first embedding call runs in the existing worker's native IO thread. A lock
    prevents concurrent requests from downloading/loading several copies. Failures
    propagate; no fake vectors or empty-success responses are substituted.
    """

    def __init__(self) -> None:
        self._model = None
        self._lock = Lock()

    def _get_or_load_cpu_embedding_model(self):
        """Load/cache the normalized CPU MiniLM client under a thread lock."""
        with self._lock:
            if self._model is None:
                from langchain_huggingface import HuggingFaceEmbeddings

                self._model = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return normalized vectors for texts; the first call may download/load MiniLM."""
        return self._get_or_load_cpu_embedding_model().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Return one normalized query vector using the same cached CPU model."""
        return self._get_or_load_cpu_embedding_model().embed_query(text)


@lru_cache(maxsize=1)
def get_vector_embedding_model() -> Embeddings:
    """Return the shared lazy CPU embedding client without downloading or loading weights."""
    return LazyCPUEmbeddingModel()


@lru_cache(maxsize=1)
def get_document_vector_index() -> DocumentVectorIndex:
    """Open the persistent Chroma document index using the shared embedding model.

    Returns:
        Shared DocumentVectorIndex with lazy CPU embeddings, used by background
        indexing and scoped retrieval. Opening the index does not download weights.

    Raises:
        Exception: If the persistent Chroma collection cannot be opened. Embedding
            load failures are raised later by the actual indexing/retrieval operation.
    """
    return DocumentVectorIndex(VECTOR_DB_PERSIST_DIR, get_vector_embedding_model())
