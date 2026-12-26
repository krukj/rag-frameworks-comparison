from llama_index.core import Document, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from rag_frameworks_comparison.config import EMBEDDING_MODEL, RetrieverConfig
from rag_frameworks_comparison.retrievers.base import BaseNativeRetriever


class NativeLlamaRetriver(BaseNativeRetriever):
    def __init__(
        self, docs: list[dict], dataset: str, embedding_model: str = EMBEDDING_MODEL
    ):
        super().__init__(docs, dataset)
        llama_docs = [
            Document(text=d["text"], metadata={"title": d["title"]}) for d in docs
        ]
        self.embed_model = HuggingFaceEmbedding(model_name=embedding_model)
        # from_documents automatically splits documents into chunks
        self.index = VectorStoreIndex.from_documents(
            documents=llama_docs, embed_model=self.embed_model, show_progress=True
        )
        self.retriever = self.index.as_retriever(similarity_top_k=RetrieverConfig.K)

    def retrieve(self, query: str, k: int) -> list[dict]:
        nodes = self.retriever.retrieve(query)
        return [
            {"title": node.metadata["title"], "text": node.get_content()}
            for node in nodes
        ]
