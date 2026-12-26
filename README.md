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
## Before running experiments
1. Run `data_prep.py` to load HotpotQA dataset, chunk it and save into a directory:
```bash
uv run python -m rag_frameworks_comparison.data_prep
```
2. Create embeddings of documents and questions:
```bash
uv run python -m rag_frameworks_comparison.embedding
```
## Running an experiment
1. Complete [Before running experiments](#before-running-experiments)
2. See which datasets and frameworks are available by running 
    ```bash
    uv run pythom -m rag_frameworks_comparison.run_evaluation --help
    ```  
    After choosing one of the datasets run (choosing framework is optional - runs all frameworks at default):
    1. For controlled experiment:
    ```bash
    uv run python -m rag_frameworks_comparison.run_evaluation --mode controlled -d {dataset} -fr {framework}
    ```
    2. For experiment with native setups:
    ```bash
    uv run python -m rag_frameworks_comparison.run_evaluation --mode native -d {dataset} -fr {framework}
    ```

## LongRAG
`longrag` runs in native mode only:
```bash
uv run python -m rag_frameworks_comparison.run_evaluation --mode native -d HOTPOTQA -fr longrag
```
The first HotpotQA run downloads the document grouping from `TIGER-Lab/LongRAG` (about 881 MB).
The main metrics cut the retrieved units to 3 titles. Metrics for 3 whole units, with the number of
titles and tokens returned, are logged and saved under `unit_level` in `longrag_per_query.jsonl`.
