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
3. Set up the environment variable
```bash
echo "PYTHONPATH=." > .env
```
## Running the project
1. Run `data_prep.py` to load HotpotQA dataset, chunk it and save into a directory:
```bash
uv run src.rag_frameworks_comparison.data_prep.py
```
2. Create embeddings of documents and questions:
```bash
uv run src.rag_frameworks_comparison.embedding.py
```