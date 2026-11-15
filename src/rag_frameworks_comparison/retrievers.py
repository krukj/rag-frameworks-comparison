from abc import ABC, abstractmethod
import numpy as np

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode, QueryBundle

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore



class BaseRetriever(ABC):
    def __init__(self, chunk_embeds: np.ndarray, query_embeds: np.ndarray):
        self.chunk_embeds = chunk_embeds
        self.query_embeds = query_embeds

    @abstractmethod
    def retrieve(self, query_idx: int, n: int) -> list[int]:
        ...

class NumpyRetriever(BaseRetriever):
    def __init__(self, chunk_embeds, query_embeds):
        super().__init__(chunk_embeds, query_embeds)

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        scores = self.chunk_embeds @ self.query_embeds[query_idx]
        return np.argsort(-scores)[:n].tolist()


class LlamaRetriever(BaseRetriever):
    def __init__(self, chunk_embeds, query_embeds, chunks: list[dict]):
        super().__init__(chunk_embeds, query_embeds)
        self.nodes : list[TextNode] = []

        for i, chunk in enumerate(chunks):
            node = TextNode(text=chunk['text'], metadata={"chunk_idx": i, "title": chunk['title']})
            node.embedding = chunk_embeds[i].tolist()
            self.nodes.append(node)

        self.embed_model = MockEmbedding(chunk_embeds.shape[1])
        self.index = VectorStoreIndex(self.nodes, embed_model=self.embed_model)

        self.retriever = None


    def retrieve(self, query_idx: int, n: int) -> list[int]:
        if self.retriever is None or self.retriever.similarity_top_k != n:
            self.retriever = self.index.as_retriever(similarity_top_k=n)
        
        query_embed = self.query_embeds[query_idx]

        bundle = QueryBundle(query_str='', embedding=query_embed)
        nodes_retrieved = self.retriever.retrieve(bundle)

        chunk_idxs = [node.metadata['chunk_idx'] for node in nodes_retrieved]

        return chunk_idxs

class PrecomputedEmbeddings(Embeddings):
    def __init__(self, documents, chunk_embeds):
        self.vectors = {doc.page_content: vector.tolist() for doc, vector in zip(documents, chunk_embeds)}

    def embed_documents(self, texts):
        return [self.vectors[text] for text in texts]

    def embed_query(self, text):
        raise NotImplementedError("Use precomputed query embeddings instead.")

class LangChainRetriever(BaseRetriever):
    def __init__(self, chunk_embeds, query_embeds, chunks: list[dict]):
        super().__init__(chunk_embeds, query_embeds)
        self.documents = [Document(page_content=chunk["text"], metadata={"chunk_idx": i, "title": chunk["title"]}) for i, chunk in enumerate(chunks)]
        self.embed_model = PrecomputedEmbeddings(self.documents, chunk_embeds)
        self.vector_store = InMemoryVectorStore(embedding=self.embed_model)

        self.vector_store.add_documents(self.documents)

    def retrieve(self, query_idx: int, n: int) -> list[int]:
        results = self.vector_store.similarity_search_by_vector(
            embedding=self.query_embeds[query_idx].tolist(),
            k=n,
        )

        return [doc.metadata["chunk_idx"] for doc in results]