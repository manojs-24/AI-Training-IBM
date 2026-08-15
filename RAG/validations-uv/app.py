import os
import streamlit as st
import chromadb
from dotenv import load_dotenv
from openai import OpenAI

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

# -------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# -------------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY is not loaded. Please check your .env file.")
    st.stop()

client = OpenAI(api_key=api_key)
chroma_client = chromadb.Client()

# -------------------------------
# 2. PAGE CONFIGURATION
# -------------------------------
st.set_page_config(page_title="Multi PDF RAG", page_icon="📚", layout="wide")

st.title("📚 Multi-PDF RAG - Rule-Based Metadata Filtering")
st.write("Upload multiple PDFs and ask questions. The application automatically selects a document category using predefined rules.")



# -------------------------------
# 15. STREAMLIT UI
# -------------------------------
uploaded_files = st.file_uploader("Upload multiple PDF documents", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    all_chunks = []
    with st.spinner("Processing multiple PDF documents..."):
        for uploaded_file in uploaded_files:
            pages_text = extract_text_from_pdf(uploaded_file)
            filename_lower = uploaded_file.name.lower()
            if any(kw in filename_lower for kw in CATEGORY_RULES["HR"]): category = "HR"
            elif any(kw in filename_lower for kw in CATEGORY_RULES["Finance"]): category = "Finance"
            elif any(kw in filename_lower for kw in CATEGORY_RULES["IT"]): category = "IT"
            elif any(kw in filename_lower for kw in CATEGORY_RULES["Legal"]): category = "Legal"
            else: category = "Other"
            pdf_chunks = create_chunks(pages_text, uploaded_file.name, category)
            all_chunks.extend(pdf_chunks)

    st.success(f"Processed {len(uploaded_files)} PDFs and created {len(all_chunks)} chunks.")

    st.subheader("Document Metadata")
    for filename in set(chunk["filename"] for chunk in all_chunks):
        file_chunks = [chunk for chunk in all_chunks if chunk["filename"] == filename]
        st.write(f"📄 {filename} | Category: {file_chunks[0]['category']}")

    # -------------------------------
    # Query Input
    # -------------------------------
    query = st.text_input("Ask a question about your documents:")

    if query:
        # Detect category
        detected_category = detect_category_rule_based(query)
        st.info(f"Rule-based category detected: **{detected_category}**")

        # Filter chunks
        filtered_chunks = filter_chunks_by_category(all_chunks, detected_category)
        if not filtered_chunks:
            st.warning("No documents found for this category.")
            st.stop()

        st.write(f"Searching across {len(filtered_chunks)} filtered chunks.")

        # Create indexes
        with st.spinner("Creating filtered search indexes..."):
            filtered_collection = create_chroma_collection(filtered_chunks, "filtered_rag_demo")
            filtered_bm25 = create_bm25_index(filtered_chunks)

        # Semantic Retrieval
        semantic_results = semantic_retrieval(query, filtered_collection, top_k=10)

        # BM25 Retrieval
        keyword_results = keyword_retrieval(query, filtered_bm25, filtered_chunks, top_k=10)

        # Reciprocal Rank Fusion
        reranked_results = reciprocal_rank_fusion(semantic_results, keyword_results)
        final_results = reranked_results[:3]

        # Generate Answer
        answer = generate_answer(query, final_results)

        # Display Answer
        st.subheader("Answer")
        st.write(answer)

            # -------------------------------
        # Display Sources
        # -------------------------------
        st.subheader("Retrieved Sources")
        for i, chunk in enumerate(final_results):
            with st.expander(f"Result {i+1} | {chunk['filename']} | Page {chunk['page']}"):
                st.write(chunk["text"])
                st.write(f"Category: {chunk['category']}")
                st.write(f"RRF Score: {chunk['rrf_score']:.6f}")
