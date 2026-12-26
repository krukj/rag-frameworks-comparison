from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_frameworks_comparison.config import EMBEDDING_MODEL, RetrieverConfig
from rag_frameworks_comparison.retrievers.base import BaseNativeRetriever


class NativeLangChainRetriever(BaseNativeRetriever):
    def __init__(
        self, docs: list[dict], dataset: str, embedding_model: str = EMBEDDING_MODEL
    ):
        super().__init__(docs, dataset)
        langchain_docs = [
            Document(page_content=d["text"], metadata={"title": d["title"]}) for d in docs
        ]
        splitter = RecursiveCharacterTextSplitter()
        chunks = splitter.split_documents(langchain_docs)

        self.embed_model = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vector_store = InMemoryVectorStore.from_documents(documents=chunks, embedding=self.embed_model)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": RetrieverConfig.K})

    def retrieve(self, query: str, k: int) -> list[dict]:
        docs = self.retriever.invoke(query)
        return [
            {"title": doc.metadata["title"], "text": doc.page_content} for doc in docs
        ]
