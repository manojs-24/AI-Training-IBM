import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

# Document Loaders
from langchain_community.document_loaders import PyPDFLoader

# Text Splitters
from langchain_text_splitters import RecursiveCharacterTextSplitter

# OpenAI
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Vector Store
from langchain_chroma import Chroma

# Prompt
from langchain_core.prompts import ChatPromptTemplate

# RAG Chain (Classic compatibility package)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_classic.chains.retrieval import (
    create_retrieval_chain,
)


# -----------------------------
# Load Environment Variables
# -----------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OPENAI_API_KEY not found in .env file.")
    st.stop()

# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Simple RAG")

st.title("📚 LangChain RAG Demo")

uploaded_pdf = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_pdf:

    # Save uploaded PDF to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_pdf.getbuffer())
        pdf_path = tmp_file.name

    # -----------------------------
    # Load PDF
    # -----------------------------

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    st.success(f"Loaded {len(documents)} pages")

    # -----------------------------
    # Split into chunks
    # -----------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    st.write(f"Chunks Created: {len(chunks)}")

    # -----------------------------
    # Embeddings
    # -----------------------------

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # -----------------------------
    # Chroma Vector Store
    # -----------------------------

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # -----------------------------
    # Retriever
    # -----------------------------

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # -----------------------------
    # LLM
    # -----------------------------

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    # -----------------------------
    # Retrieval QA
    # -----------------------------

    prompt = ChatPromptTemplate.from_template("""
    Answer the question using only the provided context.

    Context:
    {context}

    Question:
    {input}
    """)

    document_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=prompt
    )

    qa = create_retrieval_chain(
        retriever,
        document_chain
    )

    # -----------------------------
    # Ask Question
    # -----------------------------

    question = st.text_input("Ask a question")

    if question:

        with st.spinner("Thinking..."):
            response = qa.invoke({"input": question})

        st.subheader("Answer")
        st.write(response["answer"])