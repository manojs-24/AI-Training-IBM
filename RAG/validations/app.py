import os
import streamlit as st
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
from eval import run_evaluation

# -----------------------------
# Load Environment
# -----------------------------
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# -----------------------------
# Streamlit Page
# -----------------------------
st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF RAG Assistant")
st.write("Upload a PDF and ask questions about its content.")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file is not None:

    if st.button("Evaluate Model"):

        with st.spinner("Running Evaluation..."):

            st.session_state["results"] = run_evaluation(uploaded_file)

        st.success("Evaluation Completed!")



if "results" in st.session_state:

    results = st.session_state["results"]

    st.subheader("📊 Evaluation Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Faithfulness",
            f"{results['faithfulness'].mean():.3f}"
        )

        st.metric(
            "Context Precision",
            f"{results['llm_context_precision_with_reference'].mean():.3f}"
        )

        st.metric(
            "Answer Correctness",
            f"{results['answer_correctness'].mean():.3f}"
        )

    with col2:
        st.metric(
            "Answer Relevancy",
            f"{results['answer_relevancy'].mean():.3f}"
        )

        st.metric(
            "Context Recall",
            f"{results['context_recall'].mean():.3f}"
        )

    st.subheader("Detailed Results")

    st.dataframe(results)