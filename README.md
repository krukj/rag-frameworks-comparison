# When does a RAG framework actually matter?

## Prerequisites and setup
1. Install `uv` and clone the repository:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/krukj/rag-frameworks-comparison.git
cd rag-frameworks-comparison
```
2. Install project dependencies:
```bash
uv sync
```
3. Create `.env` file based on `.env.template`
## Running the project
1. Run `data_prep.py` to load HotpotQA dataset, chunk it and save into a directory:
```bash
uv run python -m rag_frameworks_comparison.data_prep
```
2. Create embeddings of documents and questions:
```bash
uv run python -m rag_frameworks_comparison.embedding
```