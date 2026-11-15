from abc import ABC, abstractmethod
import numpy as np

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode, QueryBundle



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