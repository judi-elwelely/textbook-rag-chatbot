"""Step 3, 4 and 5: embeddings, FAISS index and similarity search."""
from dataclasses import dataclass
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from . import config
from .loader import read_pages, split_pages


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        # The bundled weights are half precision; 32-bit is faster on a CPU.
        model_kwargs={"device": "cpu", "model_kwargs": {"dtype": "float32"}},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )


@dataclass
class ChapterIndex:
    name: str
    pages: int
    chunks: list[Document]
    store: FAISS

    @property
    def dimensions(self) -> int:
        return self.store.index.d

    @property
    def vectors(self) -> int:
        return self.store.index.ntotal

    def search(self, query: str, k: int = config.TOP_K) -> list[tuple[Document, float]]:
        """The k closest chunks with their cosine similarity (1 = same meaning)."""
        found = self.store.similarity_search_with_score(query, k=k)
        return [(document, float(score)) for document, score in found]


def build_index(source, name: str) -> ChapterIndex:
    pages = read_pages(source)
    chunks = split_pages(pages)
    # The vectors have length 1, so the inner product is the cosine similarity.
    store = FAISS.from_documents(
        chunks, get_embeddings(), distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
    )
    return ChapterIndex(name=name, pages=len(pages), chunks=chunks, store=store)
