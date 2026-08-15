import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage

from agents.retrieval_agent import set_vectorstore
from graph import build_graph

# Load API Key
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Streamlit UI
st.title("LangGraph RAG")

pdf = st.file_uploader("Upload PDF", type="pdf")

if pdf:

    # Reset conversation history whenever a new PDF is uploaded
    if "last_pdf" not in st.session_state or st.session_state.last_pdf != pdf.name:
        st.session_state.conversation_history = []
        st.session_state.last_pdf = pdf.name

    # Initialise history list if not yet present (same PDF, page rerun)
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []

    with open(pdf.name, "wb") as f:
        f.write(pdf.getbuffer())

    # Load PDF
    docs = PyPDFLoader(pdf.name).load()

    # Chunking
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    ).split_documents(docs)

    print("Total chunks : ", len(chunks))

    # Create Vector Store
    vs = Chroma.from_documents(
        chunks,
        OpenAIEmbeddings(model="text-embedding-3-small")
    )

    # Create Retriever
    set_vectorstore(vs)

    # Build LangGraph
    graph = build_graph()

    # Clear history button
    if st.button("Clear Conversation History"):
        st.session_state.conversation_history = []
        st.rerun()

    # User Question
    q = st.text_input("Question")

    if q:

        result = graph.invoke(
            {
                "question": q,
                "original_question": q,          # preserved for history (pre-rewrite)
                "documents": [],
                "answer": "",
                "evaluation": {},
                "retry_count": 0,
                "conversation_history": st.session_state.conversation_history,
            }
        )

        # Persist updated history for the next turn
        st.session_state.conversation_history = result["conversation_history"]

        st.write("Rewritten Question:", result["question"])
        st.write("Retrieved Chunks:", len(result["documents"]))

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("Evaluation Scores")

        scores = result["evaluation"]

        st.write(f"Faithfulness : {scores['faithfulness']:.3f}")
        st.write(f"Context Precision : {scores['context_precision']:.3f}")
        st.write(f"Context Recall : {scores['context_recall']:.3f}")

    # Conversation history display
    if st.session_state.conversation_history:
        with st.expander("Conversation History", expanded=False):
            for msg in st.session_state.conversation_history:
                if isinstance(msg, HumanMessage):
                    st.markdown(f"**You:** {msg.content}")
                elif isinstance(msg, AIMessage):
                    st.markdown(f"**Assistant:** {msg.content}")