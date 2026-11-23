"""Run the production app with deterministic embeddings in isolated Docker acceptance only."""

import hashlib

from langchain_core.embeddings import Embeddings

from src.backend.indexing import resources


class AcceptanceEmbeddings(Embeddings):
    """Create repeatable CPU vectors without downloading weights in the acceptance stack."""

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.0] * 16
        for word in text.lower().split():
            vector[hashlib.sha256(word.encode()).digest()[0] % 16] += 1.0
        return vector


# Patch only this explicit test entrypoint. Production imports no acceptance code.
resources.get_vector_embedding_model = lambda: AcceptanceEmbeddings()
from src.backend.app import app  # noqa: E402,F401
