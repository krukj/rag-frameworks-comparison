# Code and data changes still to do (found while revising the Phase 2 report)

No code was written. The report in `report/phase2/` was revised following `plan.md`. This file lists what has to be changed or run in the repository so that the report becomes complete and every claim in it can be verified. Items are ordered by how much of the report depends on them.

Red `[TBD: ...]` markers in the report (macro `\tbd{}` in `main.tex`) show every place that waits for a value from this list. Remove the markers once the values are in.

---

## A. Needed to fill the report (blocks the TBD markers)

### A1. Sample-statistics script
New script, for example `src/rag_frameworks_comparison/eda_sample.py`, that reads `corpus/<DATASET>/{ground_truth,docs,chunks}.json` and writes `results/eda/sample_stats.json` and the two figures. It has to produce:

| Report place | Value |
|---|---|
| `tab:eda_sample` (06-eda) and `tab:poc_quality` caption (poc.tex) | realised number of questions (QASPER ≥ 500, NQ ≤ 500) |
| `tab:eda_sample` | number of documents in the corpus (HotpotQA unique paragraphs, QASPER papers, NQ passages) |
| `tab:eda_sample` | number of chunks (E1, 300/50) |
| `tab:eda_sample` | chunk length in characters, mean and P95 (before the `Title:` prefix) |
| `tab:eda_sample` | document length in characters, P50 and P95 |
| `tab:eda_sample` | question length in words, mean and P95 |
| `tab:eda_sample` | gold documents per question, mean (HotpotQA, NQ) |
| `tab:eda_sample` | realised bridge/comparison share of the 500 HotpotQA questions; answer-type shares of the QASPER sample |
| `tab:eda_sample` | duplicate question strings (after lowercasing and whitespace normalisation) in each sample |
| `tab:eda_sample` | number of gold documents shared by at least two sampled questions |
| `tab:eda_sample` | number of duplicate titles and duplicate chunk texts in the corpus |
| 06-eda, NQ bullet | mean number of positively judged passages per NQ query in the sample |

Figures (the report already includes them through `\figorplaceholder` and prints a red placeholder until the files exist):
- `report/phase2/sections/figures/eda_length_distributions.pdf`: three panels per dataset (question length in words; document length in characters, log axis; chunk length in characters), see caption of `fig:eda_lengths`.
- `report/phase2/sections/figures/eda_label_distributions.pdf`: HotpotQA question type and QASPER answer type, shares of the sampled questions, see caption of `fig:eda_labels`.

Optional: reuse the code of `notebooks/00_data_eda.ipynb` (it produces the raw-split statistics). Check that its numbers match `tab:eda_raw_comparison`.

### A2. Corpus-encoding time and memory (offline cost)
The report says "no training, only one-time corpus encoding" and has a TBD for its time and peak memory.
- `embedding.py` already stores `doc_embed_s` and `query_embed_s` in `embeddings/<DATASET>/embedding_meta.json`. Copy these numbers into `07-poc-results.tex`.
- Peak memory of the encoding is not measured. Wrap `create_embeddings` with the existing `MemoryMonitor` and add `peak_rss_mib` to `embedding_meta.json`, then rerun `embedding.py`.
- Also read `dim` from the same file for `tab:hyperparameters`.

### A3. Model identification
- Pin the revision (commit hash) of `alphaedge-ai/Qwen3-Embedding-eng-16384` (HuggingFace model card) and save it in `embedding_meta.json`. The report has a TBD in `tab:hyperparameters`.
- Read the model card and decide how to describe the "eng-16384" variant in one sentence (it is not described in the report yet; Q&A 10 in the rebuttal claims a 16k context window and a strong MTEB result for it, so check both claims against the model card or against the base Qwen3-Embedding paper).

### A4. Commit and tag for the submission
Create the tag or note the commit hash of the Phase 2 submission and insert it in `07-poc-results.tex` (Section "Reproducing the Results", TBD). Check that the merge request to the course repository (`grant-TraDA/NLP-2026W`) contains the EDA notebook, the code, and a README that reproduces one result.

---

## B. Problems in the code that affect how the results may be read (the report now states them as limitations; fixing them removes the limitations)

### B1. FlashRAG native: initialisation time is not comparable (Limitation 7)
`retrievers/native/flashrag.py::_prepare_files` encodes the corpus and builds the FAISS index inside `__init__`, but only if the files do not exist. The reported 3.0--4.1 s therefore measure index loading from an earlier run, while LlamaIndex and LangChain (419 s, 301 s, ...) include corpus encoding. Needed:
- delete `corpus/<D>/native_chunks_flashrag.jsonl` and `embeddings/<D>/native_flat_ip.index` before the timed run, or measure and store the offline encoding time separately in `*_resources.json`;
- rerun `run_evaluation --mode native` for FlashRAG and update `tab:poc_efficiency` and the text of Section "Runtime and memory" (the report currently says the index was "evidently built by an earlier run", which should be confirmed or corrected).

### B2. Native systems retrieve fewer chunks than controlled systems (Limitation 6)
`NativeLlamaRetriver`, `NativeLangChainRetriever` and `NativeFlashRAGRetriever` retrieve `RetrieverConfig.K = 3` chunks and then deduplicate to titles, so they can return fewer than three titles; the controlled retrievers retrieve `N_CHUNKS = 9`. Decide:
- either retrieve 9 chunks in native mode too (and rerun E2), which makes the budget equal;
- or keep the current behaviour and keep Limitation 6 in the report.
In both cases `run_native` ignores the `k` argument of `retrieve` for the number of chunks (uses `K` internally); make this explicit or consistent.

### B3. Memory and order effects (Limitation 7)
`run_evaluation.py` runs the selected systems in one process, and in controlled mode the previous `retriever` object is still alive while the next one is constructed (no `del` / `gc.collect()`, unlike native mode). Absolute RSS of later systems is therefore inflated. Needed:
- run each system in a fresh process (for example a shell loop or `subprocess` per system), or at least `del retriever; gc.collect()` after every system in controlled mode;
- record the run order, and rerun `tab:poc_efficiency`.

### B4. Repeated timing runs (Limitations 5 and 8; Phase 3)
Latency and memory are from a single run. Add a `--repeats` option (at least 3) to `run_evaluation.py` that stores one latency array and one resource file per repeat, and a small script to report mean and standard deviation over repeats. Needed for the "≥ 3 runs with spread" requirement in Phase 3.

### B5. Bootstrap confidence intervals (deferred to Phase 3; Rebuttal 18, 19)
Script that reads `results/<D>/<mode>/<system>.npy` (per-question metrics) and computes a 95 % percentile bootstrap interval of each metric and a paired bootstrap interval of the difference between two systems (resampling questions; for QASPER resample papers, because questions of one paper are dependent). Output as a table for the Phase 3 report.

### B6. Per-question parity audit (deferred; Q&A 19)
Script that compares the chunk-index lists returned by NumPy, LlamaIndex, LangChain and FlashRAG for every question in controlled mode (the retrievers return chunk IDs, so this is a direct comparison) and reports the number of questions with a different list, and for these the reason (ties in scores, normalisation). Needs one change: `run()` in `evaluate.py` currently saves only metrics and latencies, so also save the retrieved chunk IDs (for example `<system>_retrieved.npy`).

### B7. Aggregation script for the tables
The report says (Section "Reproducing the Results") that `tab:poc_quality` is the mean of the per-question metric arrays and `tab:poc_efficiency` is computed from the latency arrays and the resource files. There is no script that produces these tables. Add one (for example `src/rag_frameworks_comparison/make_tables.py`) that writes LaTeX or CSV, so that the tables can be regenerated and checked. It should also store the hardware, Python and package versions with the results.

### B8. Stratified sampling for HotpotQA (optional)
`data_prep.py` contains `# TODO add stratified sampling for HOTPOTQA`. The report states that sampling is not stratified and reports the realised ratio, so no change is required. If the team prefers stratification, change the sampling, rerun everything and change Section "Corpus Construction", rebuttal Q&A 4 and Table `tab:eda_sample`.

### B9. HotpotQA `validation` sample (Phase 3; Q&A 10)
Add a configuration option for the split used in `config.py` (`DATASETS["HOTPOTQA"].split`) and for the training questions of the fine-tuned encoder (Phase 3), together with a check that no gold title of the evaluation questions occurs in the training set (see Section "Datasets and Splits").

### B10. Smaller code remarks
- `BM25Retriever` does not inherit from `BaseRetriever` (it works, but is inconsistent).
- `evaluate.retrieve` is only used by the tests.
- `tests.py` covers the metric functions; add tests for `score` with two gold titles and for the dedup logic in the native retrievers (to back the metric definitions in the report).
- Add `.env.template` content description to the README (the file exists but the README does not say what is in it).

---

## C. README changes (criterion 2.6, "a stranger reproduces one result from the README alone")

- `README.md` contains the typo `pythom` in both `run_evaluation` commands.
- It says that `data_prep.py` loads "HotpotQA dataset"; it processes HotpotQA, QASPER and NQ (NQ downloads the 2.68M-passage corpus and filters it, which needs disk space and time; state the expected size and runtime).
- State: Python version (≥ 3.13), hardware used for the reported numbers, expected runtime of each step, the dataset names accepted by `-d` (`HOTPOTQA`, `QASPER`, `NQ`), the framework names accepted by `-fr` (`numpy`, `bm25`, `llama_index`, `langchain`, `flashrag`), the output paths (`corpus/`, `embeddings/`, `results/<DATASET>/<mode>/`), seed (`config.SEED = 42`), and one worked example with the expected numbers (for example NQ, controlled, NumPy: Recall@3 0.992).
- Explain how to regenerate the report tables (after B7) and the EDA figures (after A1).
- Add a note on `uv.lock` (versions are pinned there).

---

## D. Facts in the report to verify (not code)

The following were written from the sources named, not from this repository. Please check them before submission.

1. **New rows of `tab:sota_overview`** that were not already in the report: Karpukhin et al. (top-20 accuracy 78.4 vs 59.1 on NQ test, 21M passages), Muennighoff et al. (8 tasks, 58 datasets, 112 languages), Dasigi et al. (5,049 questions, 1,585 papers), HotpotQA (113k questions), NQ (more than 300k training examples), FEVER (185k claims), BART (gains of up to 6 ROUGE), LongRAG (long units "about 4K tokens"), and the dataset/split named for the Lewis et al. NQ result (test). Compare each with the original paper.
2. **Bibliography:** the new entries (`karpukhin-etal-2020-dense`, `muennighoff-etal-2023-mteb`, `dasigi-etal-2021-dataset`), the MS MARCO entry (CoCo@NIPS 2016, CEUR-WS Vol. 1773, URL), and the full author list of Gao et al. Check whether LongRAG, MiniRAG, Gao et al. and SearchQA have published versions; if so, replace the `@misc`/arXiv entries (the rebuttal point 23 currently says that no venue version is known).
3. **Verbatim review text:** the rebuttal contains condensed remarks. Rules §6 asks to quote every remark. Paste the exact text of the 25 written remarks and of the 22 Q&A questions, and name the reviewer for each written remark (the rebuttal only says "Anna Wróblewska and Filip Kucia").
4. **Contribution table (appendix):** the controlled LangChain/LlamaIndex retrievers were swapped to follow the git history (`add llama framework` by Tomasz, `add langchain` by Nadia on 2026-11-15), which contradicted the old table and the old timeline row. FlashRAG (controlled) was added to Julia's row (`add flashrag notebook`). Check the hours (20/20/15 for Phase 2; 3/3/3 for Phase 1, which look low for a 4-page review) and the tasks against what each person actually did, and add the new report work of this revision to the right person.
5. **Timeline appendix:** the deferred tasks (Q&A 3, 5, 10, 13, 14, 15, 17, 19, confidence intervals) were assigned to owners following the existing task ownership in each week. Confirm the owners with the team.
6. **Hardware statement:** the report says the PoC ran on a MacBook Pro (Apple M5, 8 GB, macOS) with PyTorch MPS; the code does not set a device explicitly (HuggingFace/SentenceTransformers pick one), so confirm that MPS was really used for the E2 encoding.
7. **LLM-use declaration (`09-llm-use.tex`):** it names Gemini 3.1 Pro and Claude, and states that no LLM was used for the experiment code or the results. Confirm that this is complete and true.
8. **Deadline:** the rules list Phase 2 as due 2.12; the last commits are dated 2026-12-05. Check whether the one free 48 h delay applies and whether a late penalty is possible.
9. **Folder name:** the submission folder must be named `kruk_serafin_zywicki` (same order as in Milestone 1; check the Milestone 1 order).
10. **Compilation:** LaTeX is not installed in this environment, so the revised report was **not compiled**. Compile with `pdflatex` + `biber` and check for undefined references (`??`), overfull boxes, the `xltabular`/`\onecolumn` blocks (`tab:sota_overview`, rebuttal tables) and the layout of the new tables. Delete `main.bcf-SAVE-ERROR` from `report/phase2/`.
