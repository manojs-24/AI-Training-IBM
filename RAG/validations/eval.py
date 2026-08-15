import os
import warnings
import pandas as pd
warnings.filterwarnings('ignore')
from dotenv import load_dotenv
from openai import OpenAI
from utils import (
    extract_text_from_pdf,
    chunk_pages,
    create_vector_db,
    retrieve,
    generate_answer
)
import re
from ragas.embeddings import LangchainEmbeddingsWrapper


# ---- Set your OpenAI API key here ----------------------------------------
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)
# --------------------------------------------------------------------------

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# RAGAS v0.2+ uses class-based metrics and EvaluationDataset
from ragas import evaluate, EvaluationDataset
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    AnswerCorrectness,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ragas.run_config import RunConfig
# Shared LLM + embeddings for RAGAS evaluation
ragas_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)
langchain_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

ragas_emb = LangchainEmbeddingsWrapper(
    langchain_embeddings
)

# Instantiate each metric as an object (required in RAGAS v0.2+)
metric_faithfulness       = Faithfulness(llm=ragas_llm)
metric_answer_relevancy   = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)
metric_context_precision  = LLMContextPrecisionWithReference(llm=ragas_llm)
metric_context_recall     = LLMContextRecall(llm=ragas_llm)
metric_answer_correctness = AnswerCorrectness(llm=ragas_llm, embeddings=ragas_emb)
def run_evaluation(pdf_file):
    pages = extract_text_from_pdf(pdf_file)
    chunks = chunk_pages(pages)
    collection = create_vector_db(chunks)
    import json

    dataset = []

    for chunk in chunks:

        prompt = f"""
    You are creating an evaluation dataset.

    Generate EXACTLY ONE high-quality question-answer pair from the context.

    The question should test an important fact or policy.

    Return ONLY valid JSON.

    Format:

    [
        {{
            "question": "",
            "ground_truth": ""
        }}
    ]

    Context:
    {chunk["text"]}
    """

        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )

        pairs = json.loads(
            response.choices[0].message.content
        )

        dataset.extend(pairs)

    df = pd.DataFrame(dataset)

    eval_set = []

    for _, row in df.iterrows():

        question = row["question"]

        ground_truth = row["ground_truth"]

        retrieved = retrieve(
            question,
            collection
        )

        answer = generate_answer(
            question,
            retrieved
        )

        contexts = [
            chunk["text"]
            for chunk in retrieved
        ]

        eval_set.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth
            }
        )

    ragas_samples = []

    for sample in eval_set:

        ragas_samples.append(

            SingleTurnSample(

                user_input=sample["question"],

                response=sample["answer"],

                retrieved_contexts=sample["contexts"],

                reference=sample["ground_truth"]

            )

        )

    ragas_dataset = EvaluationDataset(
        samples=ragas_samples
    )

    print(
        f"RAGAS Dataset Size: {len(ragas_dataset.samples)}"
    )

    

    run_config = RunConfig(
        max_workers=1,
        max_retries=5
    )

    all_metrics = [
        metric_faithfulness,
        metric_answer_relevancy,
        metric_context_precision,
        metric_context_recall,
        metric_answer_correctness,
    ]

    results = evaluate(
        dataset=ragas_dataset,
        metrics=all_metrics,
        run_config=run_config
    )

    df_results = results.to_pandas()
    return df_results