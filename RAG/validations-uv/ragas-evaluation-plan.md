# RAGAS Evaluation Implementation Plan

## Top-Level Overview

**Goal:** Complete `evaluate.py` by implementing the full RAGAS evaluation pipeline that mirrors the notebook `Ragas_Evaluation.ipynb`, but wired into the existing PDF-based RAG pipeline from `utils.py`.

**Scope:**
- Remove the dangling debug code at the bottom of `evaluate.py` (lines 319–330)
- Add a hardcoded evaluation dataset (question / ground_truth / quality-tier triples) representative of a typical HR/Finance/IT/Legal document set
- Run the RAG pipeline on each question to produce `answer` + `retrieved_contexts`
- Build a RAGAS `EvaluationDataset` from `SingleTurnSample` objects
- Evaluate all 5 metrics (individually and combined) using the already-instantiated metric objects
- Print per-sample scores and mean scores
- Print mean scores grouped by quality tier (good / medium / bad)
- Export results to `ragas_results.csv`
- Generate and save a 3-panel visualization (`ragas_results.png`)

**Non-goals:**
- Changing the RAG logic in `utils.py`
- Modifying `app.py`
- Implementing the KnowledgeGraph / TestsetGenerator path (those stubs can remain but evaluation must run without them)

---

## Sub-Tasks

---

### Sub-Task 1 — Remove dangling debug code and add a `rag()` wrapper

**Intent:**  
The bottom of `evaluate.py` (lines 319–330) has leftover test invocations (`llm.invoke("Hi")`, duplicate imports, `print("Wrapper OK")`). These must be removed. We then need a thin `rag(query)` function that wraps the existing pipeline utilities (`detect_category_rule_based`, `filter_chunks_by_category`, `semantic_retrieval`, `keyword_retrieval`, `reciprocal_rank_fusion`, `generate_answer`) to return `(answer: str, contexts: list[str])` for a given query — matching the notebook's `rag()` function shape.

**Expected Outcomes:**
- Lines 319–330 of `evaluate.py` are replaced by a clean `def rag(query: str) -> tuple[str, list[str]]` function
- The function reuses the already-built `collection` and `bm25` indexes
- It returns the answer string and a flat list of context strings (matching `SingleTurnSample.retrieved_contexts` which expects `list[str]`)

**Todo List:**
1. Delete lines 319–330 (the stray debug block)
2. Add a `rag(query)` function that:
   - Detects category from the query
   - Filters `all_chunks` by category
   - Runs `semantic_retrieval` and `keyword_retrieval` on filtered chunks (top_k=10)
   - Fuses with `reciprocal_rank_fusion`, takes top 3
   - Calls `generate_answer` and returns `(answer, [chunk["text"] for chunk in top3])`

**Relevant Context:**
- [`evaluate.py` lines 260–273](validations-uv/evaluate.py:260) — `collection` and `bm25` already built from `all_chunks`
- [`utils.py` lines 121–174](validations-uv/utils.py:121) — `semantic_retrieval`, `keyword_retrieval`, `reciprocal_rank_fusion`, `generate_answer`

**Status:** `[x] done`

---

### Sub-Task 2 — Define the evaluation dataset

**Intent:**  
Add a hardcoded `eval_set` list of dicts with `question`, `ground_truth`, and `quality` (good/medium/bad) fields. These should be generic HR/Finance/IT/Legal questions that can be answered from typical enterprise PDFs (the same domain the RAG is built for), plus intentionally unanswerable "bad" questions that are not covered by typical policy documents. This mirrors section 6 of the notebook.

**Expected Outcomes:**
- `eval_set` is a list of ≥ 6 dicts (at least 2 good, 2 medium, 2 bad)
- Each dict has keys: `question`, `ground_truth`, `quality`
- A summary is printed listing all questions with their quality tier

**Todo List:**
1. Define `eval_set` with:
   - 2 "good" questions fully answerable from standard HR/IT/Finance/Legal documents
   - 2 "medium" questions partially answerable
   - 2 "bad" questions not answerable from typical enterprise PDFs
2. Add a print loop summarising the eval set

**Relevant Context:**
- Notebook section 6 ([`Ragas_Evaluation.ipynb` lines 433–488](validations-uv/Ragas_Evaluation.ipynb))
- Category keywords in [`utils.py` lines 24–29](validations-uv/utils.py:24) — `CATEGORY_RULES` dict guides what topics map to which category

**Status:** `[x] done`

---

### Sub-Task 3 — Run the RAG pipeline over the eval set

**Intent:**  
Iterate over `eval_set`, call the `rag()` wrapper from Sub-Task 1 on each question, and store the returned `answer` and `contexts` back into each eval dict. Mirrors notebook section 7.

**Expected Outcomes:**
- Each `eval_set[i]` dict gains `answer` and `contexts` keys after this step
- A per-question summary is printed

**Todo List:**
1. Add a loop: `for sample in eval_set: sample['answer'], sample['contexts'] = rag(sample['question'])`
2. Print each question, quality tier, and first 120 chars of the answer

**Relevant Context:**
- Notebook section 7 ([`Ragas_Evaluation.ipynb` lines 541–551](validations-uv/Ragas_Evaluation.ipynb))

**Status:** `[x] done`

---

### Sub-Task 4 — Build RAGAS EvaluationDataset and run all 5 metrics

**Intent:**  
Convert `eval_set` into `SingleTurnSample` objects, wrap in an `EvaluationDataset`, then call RAGAS `evaluate()` with all 5 already-instantiated metrics. Print per-sample scores and mean scores. Mirrors notebook sections 8 and 10.

**Expected Outcomes:**
- `ragas_dataset` is a valid `EvaluationDataset`
- `res_all = evaluate(dataset=ragas_dataset, metrics=[...])` runs successfully
- `df_all` DataFrame is produced via `res_all.to_pandas()`
- Metric columns are auto-detected (excluding non-metric columns)
- Full results table is printed
- Mean scores grouped by quality tier are printed
- Overall mean scores with bar visualization are printed

**Todo List:**
1. Build `ragas_samples` list of `SingleTurnSample` objects (fields: `user_input`, `response`, `retrieved_contexts`, `reference`)
2. Wrap in `EvaluationDataset(samples=ragas_samples)`
3. Run combined evaluation with all 5 metric objects
4. Auto-detect metric columns (exclude `user_input`, `response`, `retrieved_contexts`, `reference`)
5. Attach `quality` and `question_short` columns to `df_all`
6. Print full results table, mean by tier, and overall means with ASCII bar chart

**Relevant Context:**
- Notebook sections 8 and 10 ([`Ragas_Evaluation.ipynb` lines 586–1170](validations-uv/Ragas_Evaluation.ipynb))
- Already-instantiated metrics in [`evaluate.py` lines 130–150](validations-uv/evaluate.py:130)
- `LangchainEmbeddingsWrapper` needed for `AnswerCorrectness` embeddings (seen in notebook section 9.5)

**Status:** `[x] done`

---

### Sub-Task 5 — Export CSV and generate visualization

**Intent:**  
Export the full results to `ragas_results.csv`. Mirrors notebook sections 11 and 12.

**Expected Outcomes:**
- `ragas_results.csv` saved with columns: `quality`, `question`, `answer`, `ground_truth`, + metric columns

**Todo List:**
1. Add `import matplotlib.pyplot as plt` to the imports block
2. Add `import numpy as np` if not already there (it is not currently imported in `evaluate.py`)
3. Build export DataFrame and save to CSV

**Relevant Context:**
- Notebook sections 11 and 12 ([`Ragas_Evaluation.ipynb` lines 1213–1621](validations-uv/Ragas_Evaluation.ipynb))
- `numpy` is already used in `utils.py` but not imported in `evaluate.py`

**Status:** `[x] done`

---

## Implementation Order

Sub-tasks must be implemented in order since each builds on the previous:

```
Sub-Task 1 (rag wrapper)
    → Sub-Task 2 (eval set)
        → Sub-Task 3 (run RAG)
            → Sub-Task 4 (RAGAS evaluate)
                → Sub-Task 5 (export + visualize)
```

## Open Design Decision (Resolved)

**Q: Should the eval set be hardcoded or loaded from a file?**  
**A: Hardcoded**, exactly as in the notebook, using generic enterprise-document questions (HR leave policy, IT password rules, finance expense limits, legal contract clauses). This avoids dependency on any specific PDF being present in `dataset/`. The "bad" questions intentionally ask about topics absent from typical HR/IT/Finance/Legal policies (e.g., stock price queries, personal health data).
