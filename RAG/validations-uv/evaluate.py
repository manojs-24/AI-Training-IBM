# ==========================================================
# IMPORTS
# ==========================================================

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv

import chromadb
from openai import OpenAI

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings as LangchainOpenAIEmbeddings

# --------------------------
# RAGAS
# --------------------------

from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample

# Wrappers (Required in RAGAS 0.2+)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Knowledge Graph (kept for future testset generation)
from ragas.testset.graph import (
    KnowledgeGraph,
    Node,
    NodeType,
)

# Metrics
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    AnswerCorrectness,
)

# --------------------------
# YOUR RAG FUNCTIONS
# --------------------------

from utils import (
    CATEGORY_RULES,
    detect_category_rule_based,
    extract_text_from_pdf,
    create_chunks,
    create_chroma_collection,
    create_bm25_index,
    filter_chunks_by_category,
    semantic_retrieval,
    keyword_retrieval,
    reciprocal_rank_fusion,
    generate_answer,
)

warnings.filterwarnings("ignore")

# ==========================================================
# ENVIRONMENT
# ==========================================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if OPENAI_API_KEY is None:
    raise ValueError("OPENAI_API_KEY not found.")

client = OpenAI(api_key=OPENAI_API_KEY)

chroma_client = chromadb.Client()

# ==========================================================
# LLMs
# ==========================================================

evaluation_llm = LangchainLLMWrapper(
    ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )
)

# ==========================================================
# EMBEDDINGS
# ==========================================================

evaluation_embeddings = LangchainEmbeddingsWrapper(
    LangchainOpenAIEmbeddings(model="text-embedding-3-small")
)

# ==========================================================
# RAGAS METRICS
# ==========================================================

metric_faithfulness = Faithfulness(
    llm=evaluation_llm
)

metric_answer_relevancy = AnswerRelevancy(
    llm=evaluation_llm,
    embeddings=evaluation_embeddings,
)

metric_context_precision = LLMContextPrecisionWithReference(
    llm=evaluation_llm
)

metric_context_recall = LLMContextRecall(
    llm=evaluation_llm
)

metric_answer_correctness = AnswerCorrectness(
    llm=evaluation_llm,
    embeddings=evaluation_embeddings,
)

print("=" * 60)
print("RAGAS INITIALIZED")
print("=" * 60)













# ==========================================================
# LOAD PDF DOCUMENTS
# ==========================================================

PDF_FOLDER = "dataset"

all_chunks = []
documents = []

print("=" * 60)
print("Loading PDF Documents...")
print("=" * 60)

for pdf_path in Path(PDF_FOLDER).glob("*.pdf"):

    print(f"Processing : {pdf_path.name}")

    # -------------------------
    # Extract text
    # -------------------------

    pages = extract_text_from_pdf(pdf_path)

    filename = pdf_path.name.lower()

    # -------------------------
    # Detect Category
    # -------------------------

    if any(word in filename for word in CATEGORY_RULES["HR"]):
        category = "HR"

    elif any(word in filename for word in CATEGORY_RULES["Finance"]):
        category = "Finance"

    elif any(word in filename for word in CATEGORY_RULES["IT"]):
        category = "IT"

    elif any(word in filename for word in CATEGORY_RULES["Legal"]):
        category = "Legal"

    else:
        category = "Other"

    # -------------------------
    # Create Retrieval Chunks
    # -------------------------

    chunks = create_chunks(
        pages_text=pages,
        filename=pdf_path.name,
        category=category,
        chunk_size=500,
        chunk_overlap=100,
    )

    all_chunks.extend(chunks)

    # -------------------------
    # Create LangChain Document
    # -------------------------

    full_document = "\n".join(
        page["text"]
        for page in pages
    )

    documents.append(

        Document(

            page_content=full_document,

            metadata={
                "filename": pdf_path.name,
                "category": category,
            }

        )

    )

print()
print(f"Total Documents : {len(documents)}")
print(f"Total Chunks    : {len(all_chunks)}")
print()


# ==========================================================
# BUILD CHROMA + BM25
# ==========================================================

print("=" * 60)
print("Creating Retrieval Indexes...")
print("=" * 60)

collection = create_chroma_collection(
    all_chunks,
    "evaluation_collection",
)

bm25 = create_bm25_index(
    all_chunks
)

print("Indexes Created Successfully")


# ==========================================================
# BUILD KNOWLEDGE GRAPH
# ==========================================================

print("=" * 60)
print("Building Knowledge Graph...")
print("=" * 60)

kg = KnowledgeGraph()

for doc in documents:

    kg.nodes.append(

        Node(

            type=NodeType.DOCUMENT,

            properties={

                "page_content": doc.page_content,

                "document_metadata": doc.metadata,

            },

        )

    )

print(kg)

print()

print(f"Knowledge Graph Nodes : {len(kg.nodes)}")
print(f"Knowledge Graph Relationships : {len(kg.relationships)}")







# ==========================================================
# RAG PIPELINE WRAPPER
# ==========================================================

def rag(query: str, top_k: int = 10, top_n: int = 3) -> tuple[str, list[str]]:
    """Run the full hybrid RAG pipeline for a query.

    Returns
    -------
    answer : str
        The LLM-generated answer.
    contexts : list[str]
        The top-n retrieved chunk texts used as context.
    """
    detected_category = detect_category_rule_based(query)
    filtered = filter_chunks_by_category(all_chunks, detected_category)

    if not filtered:
        # Fall back to searching all chunks when category filter yields nothing
        filtered = all_chunks

    # Build per-query indexes over the filtered subset
    filtered_collection = create_chroma_collection(
        filtered, f"eval_filtered_{abs(hash(query)) % 100000}"
    )
    filtered_bm25 = create_bm25_index(filtered)

    semantic_results = semantic_retrieval(query, filtered_collection, top_k=top_k)
    keyword_results  = keyword_retrieval(query, filtered_bm25, filtered, top_k=top_k)
    reranked         = reciprocal_rank_fusion(semantic_results, keyword_results)
    top_chunks       = reranked[:top_n]

    answer   = generate_answer(query, top_chunks)
    contexts = [chunk["text"] for chunk in top_chunks]
    return answer, contexts


# ==========================================================
# EVALUATION DATASET  (good / medium / bad quality tiers)
# ==========================================================

print("=" * 60)
print("Defining Evaluation Dataset...")
print("=" * 60)

eval_set = [
    # ── GOOD: answers fully present in standard enterprise PDFs ──
    {
        "question":    "What is the process for applying for annual leave?",
        "ground_truth": (
            "Employees apply for annual leave by submitting a leave request form "
            "to their line manager at least two weeks in advance. The manager reviews "
            "the request and approves or rejects it based on business needs and the "
            "employee's available leave balance. HR records the approved leave."
        ),
        "quality": "good",
    },
    {
        "question":    "What are the requirements for creating a strong password for company systems?",
        "ground_truth": (
            "Company passwords must be at least 12 characters long and include a mix "
            "of uppercase letters, lowercase letters, numbers, and special characters. "
            "Passwords must not contain the user's name or username, must be changed "
            "every 90 days, and must not be reused within the last 12 cycles."
        ),
        "quality": "good",
    },

    # ── MEDIUM: partially covered in typical enterprise documents ──
    {
        "question":    "What expenses are eligible for reimbursement during business travel?",
        "ground_truth": (
            "Eligible travel expenses include transportation, accommodation up to the "
            "approved hotel rate, meals up to the daily allowance, and incidental costs "
            "such as taxi fares and parking. Expenses must be supported by original "
            "receipts and submitted within 30 days of travel. Alcohol and personal "
            "entertainment are not reimbursable. Mileage for personal vehicle use is "
            "reimbursed at the approved rate per kilometre."
        ),
        "quality": "medium",
    },
    {
        "question":    "What are the key clauses in a standard employee non-disclosure agreement?",
        "ground_truth": (
            "A standard NDA includes definitions of confidential information, the "
            "obligation to keep information secret, permitted disclosures to authorised "
            "personnel, the duration of the confidentiality obligation (typically 2–5 "
            "years), exclusions for publicly available information, and remedies for "
            "breach including injunctive relief. It specifies which jurisdiction's law "
            "governs the agreement."
        ),
        "quality": "medium",
    },

    # ── BAD: answers NOT found in typical HR/IT/Finance/Legal PDFs ──
    {
        "question":    "What is the current share price of the company on the stock exchange?",
        "ground_truth": (
            "The company's current share price is $45.30 as of market close yesterday, "
            "with a market capitalisation of approximately $2.3 billion. The 52-week "
            "high is $52.10 and the 52-week low is $38.75."
        ),
        "quality": "bad",
    },
    {
        "question":    "How does the company's employee health insurance cover pre-existing conditions under the new plan?",
        "ground_truth": (
            "Under the revised health plan effective next quarter, pre-existing conditions "
            "are covered after a 6-month waiting period for new joiners. Existing employees "
            "transitioning to the new plan have all pre-existing conditions covered "
            "immediately with no waiting period. Annual coverage limits have been raised "
            "to $500,000 per individual."
        ),
        "quality": "bad",
    },
]

print(f"Evaluation set: {len(eval_set)} samples")
for i, s in enumerate(eval_set):
    print(f"  Q{i+1} [{s['quality']:6s}] {s['question'][:65]}")
print()


# ==========================================================
# RUN RAG PIPELINE ON ALL QUESTIONS
# ==========================================================

print("=" * 60)
print("Running RAG pipeline over evaluation set...")
print("=" * 60)
print()

for i, sample in enumerate(eval_set):
    answer, contexts = rag(sample["question"])
    sample["answer"]   = answer
    sample["contexts"] = contexts
    print(f"Q{i+1} [{sample['quality']:6s}]: {sample['question'][:60]}")
    print(f"Answer        : {answer[:120]}")
    print()

print("RAG complete for all samples.")
print()


# ==========================================================
# BUILD RAGAS EVALUATION DATASET
# ==========================================================

print("=" * 60)
print("Building RAGAS EvaluationDataset...")
print("=" * 60)

ragas_samples = [
    SingleTurnSample(
        user_input         = s["question"],
        response           = s["answer"],
        retrieved_contexts = s["contexts"],   # list[str]
        reference          = s["ground_truth"],
    )
    for s in eval_set
]

ragas_dataset = EvaluationDataset(samples=ragas_samples)
print(f"EvaluationDataset: {len(ragas_dataset.samples)} samples")
print()


# ==========================================================
# EVALUATE — ALL 5 METRICS COMBINED
# ==========================================================

print("=" * 60)
print("Running RAGAS Evaluation (all 5 metrics)...")
print("=" * 60)

all_metrics = [
    metric_faithfulness,
    metric_answer_relevancy,
    metric_context_precision,
    metric_context_recall,
    metric_answer_correctness,
]

res_all = evaluate(dataset=ragas_dataset, metrics=all_metrics)
df_all  = res_all.to_pandas()

# Auto-detect metric columns (exclude RAGAS input/output columns)
NON_METRIC_COLS = {
    "user_input", "retrieved_contexts", "response", "reference",
    "question", "answer", "contexts", "ground_truth", "ground_truths",
}
metric_cols = [c for c in df_all.columns if c not in NON_METRIC_COLS]

# Attach quality tier and short question label
df_all["quality"]        = [s["quality"]               for s in eval_set]
df_all["question_short"] = [s["question"][:48] + "..." for s in eval_set]

display_cols = ["quality", "question_short"] + metric_cols

print()
print("FULL RAGAS RESULTS")
print("=" * 110)
print(df_all[display_cols].to_string(index=False))

print("\nMEAN SCORES BY QUALITY TIER")
print(df_all.groupby("quality")[metric_cols].mean().round(4).to_string())

print("\nOVERALL MEAN SCORES")
for col in metric_cols:
    val = df_all[col].mean()
    bar = "|" * int(val * 25)
    print(f"  {col:<40}: {val:.4f}  {bar}")
print()


# ==========================================================
# EXPORT TO CSV
# ==========================================================

export_rows = []
for i, s in enumerate(eval_set):
    row = {
        "quality":      s["quality"],
        "question":     s["question"],
        "answer":       s["answer"],
        "ground_truth": s["ground_truth"],
    }
    for col in metric_cols:
        row[col] = df_all[col].iloc[i] if col in df_all.columns else None
    export_rows.append(row)

df_export = pd.DataFrame(export_rows)
df_export.to_csv("ragas_results.csv", index=False)
print("Saved results to ragas_results.csv")


# ==========================================================
# VISUALIZATION — 3-PANEL FIGURE
# ==========================================================

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
fig.suptitle("RAGAS Evaluation | Multi-PDF RAG + gpt-4o-mini", fontsize=14, fontweight="bold")

metric_colors = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2"]
tier_color    = {"good": "#2ecc71", "medium": "#f39c12", "bad": "#e74c3c"}

# ── Plot 1: overall mean per metric ──────────────────────────────────────────
means = df_all[metric_cols].mean()
bars  = axes[0].bar(
    range(len(metric_cols)), means.values,
    color=metric_colors[:len(metric_cols)], edgecolor="white", linewidth=1.4, width=0.6,
)
axes[0].set_xticks(range(len(metric_cols)))
axes[0].set_xticklabels([m.replace("_", "\n") for m in metric_cols], fontsize=8)
axes[0].set_ylim(0, 1.18)
axes[0].set_ylabel("Score (0-1)")
axes[0].set_title("Overall Mean per Metric", fontweight="bold")
axes[0].axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
for bar, val in zip(bars, means.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2, val + 0.03,
        f"{val:.3f}", ha="center", fontsize=9, fontweight="bold",
    )

# ── Plot 2: per-question heatmap ──────────────────────────────────────────────
mat = df_all[metric_cols].values.astype(float)
im  = axes[1].imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
axes[1].set_xticks(range(len(metric_cols)))
axes[1].set_xticklabels([m.replace("_", "\n") for m in metric_cols], fontsize=7)
ylabels = [f"Q{i+1} [{s['quality']}]" for i, s in enumerate(eval_set)]
axes[1].set_yticks(range(len(eval_set)))
axes[1].set_yticklabels(ylabels, fontsize=8)
axes[1].set_title("Per-Question Heatmap", fontweight="bold")
plt.colorbar(im, ax=axes[1], label="Score")
for r in range(mat.shape[0]):
    for c in range(mat.shape[1]):
        v = mat[r, c]
        axes[1].text(
            c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, fontweight="bold",
            color="black" if 0.25 < v < 0.8 else "white",
        )

# ── Plot 3: grouped bars by quality tier ─────────────────────────────────────
tier_means = df_all.groupby("quality")[metric_cols].mean()
tiers = [t for t in ["good", "medium", "bad"] if t in tier_means.index]
x = np.arange(len(metric_cols))
w = 0.25
for idx, tier in enumerate(tiers):
    vals = tier_means.loc[tier].values.astype(float)
    axes[2].bar(
        x + idx * w, vals, w, label=tier.capitalize(),
        color=tier_color[tier], alpha=0.85, edgecolor="white",
    )
axes[2].set_xticks(x + w)
axes[2].set_xticklabels([m.replace("_", "\n") for m in metric_cols], fontsize=7)
axes[2].set_ylim(0, 1.2)
axes[2].set_ylabel("Mean Score")
axes[2].set_title("Mean Score by Quality Tier", fontweight="bold")
axes[2].legend(fontsize=8)
axes[2].axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)

plt.tight_layout()
plt.savefig("ragas_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved as ragas_results.png")