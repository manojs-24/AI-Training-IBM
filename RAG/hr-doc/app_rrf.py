import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import faiss
from pypdf import PdfReader
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi



# load env
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("NO API Key found")
    st.stop()
client = OpenAI(api_key=api_key)


st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚", layout="wide")
st.title("Pdf RagAssistant - RRF")
st.write("Upload a pdf and ask question")

# pdf upload
uploaded_file = st.file_uploader("Upload your pdf", type=["pdf"])

# Extract text from pdf
def extract_text_from_pdf(pdf_file):
    pdf_reader = PdfReader(pdf_file)
    pages_text = []

    for page_numbner, page in enumerate(pdf_reader.pages):
        text = page.extract_text()
        if text:
            pages_text.append({"page": page_numbner+1, "text" : text})

    return pages_text


# Create chunks
def create_chunks(pages_text, chunk_size=300, chunk_overlap=50):

    chunks = []
    chunk_id = 0

    for page in pages_text:

        text = page["text"]
        page_number = page["page"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end]

            if chunk_text.strip():

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "page": page_number
                })

                chunk_id += 1

            if end >= len(text):
                break

            start = end - chunk_overlap

    return chunks







# -------------------------------------------------------------------------
# SEMANTIC WAY
# -------------------------------------------------------------------------

# Embeddings
def create_embeddings(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


# Build FAISS Index
def create_faiss_index(chunks):
    embeddings = []
    for chunk in chunks:
        embedding = create_embeddings(
            chunk["text"]
        )
        embeddings.append(embedding)
    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    index = faiss.IndexFlatL2(
        embeddings.shape[1]
    )
    index.add(embeddings)
    return index


# Semantic Retrieval
def semantic_retrieval(query, index, chunks, top_k=10):
    query_embedding = create_embeddings(query)

    query_embedding = np.array(
        [query_embedding],
        dtype="float32"
    )

    distances, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for rank, chunk_index in enumerate(indices[0]):
        chunk = chunks[chunk_index]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "page": chunk["page"],
            "distance": float(
                distances[0][rank]
            )

        })

    return results







# -------------------------------------------------------------------------
# KEYWORD WAY
# -------------------------------------------------------------------------

# Build BM25 
def create_bm25_index(chunks):
    documents = [
        chunk["text"]
        for chunk in chunks
    ]
    tokenized_documents = [
        document.lower().split()
        for document in documents
    ]
    bm25 = BM25Okapi(
        tokenized_documents
    )
    return bm25

def bm25_retrieval(query, bm25, chunks, top_k=10):

    # Tokenize the query
    tokenized_query = query.lower().split()

    # Get BM25 scores for all chunks
    scores = bm25.get_scores(
        tokenized_query
    )

    # Get indices of the top scoring chunks
    top_indices = np.argsort(scores)[
        -min(top_k, len(chunks)):
    ][::-1]

    results = []

    for chunk_index in top_indices:

        chunk = chunks[chunk_index]

        results.append({

            "chunk_id": chunk["chunk_id"],

            "text": chunk["text"],

            "page": chunk["page"],

            "score": float(
                scores[chunk_index]
            )

        })

    return results

# Build TF-IDF Vectors
def create_keyword_index(chunks):
    documents = [
        chunk["text"]
        for chunk in chunks
    ]
    vectorizer = TfidfVectorizer(stop_words="english") # it can be global but it cause issue when use multipe pdfs, users etc

    document_vectors = vectorizer.fit_transform(
        documents
    )

    return vectorizer, document_vectors


# Keyword Retrieval
def keyword_retrieval(query, vectorizer, document_vectors, chunks ,top_k=10):

    query_vector = vectorizer.transform(
        [query]
    )

    similarities = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    top_indices = similarities.argsort()[
        -top_k:
    ][::-1]

    results = []

    for index in top_indices:
        chunk = chunks[index]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "page": chunk["page"],
            "score": float(
                similarities[index]
            )
        })

    return results

















# -------------------------------------------------------------------------
# RANKING WAY
# -------------------------------------------------------------------------


# RECIPROCAL RANK FUSION
def reciprocal_rank_fusion(semantic_results,keyword_results,k=5):
    rrf_scores = {}
    chunk_data = {}

    # ----------------------------------------------
    # Process Semantic Ranking
    # ----------------------------------------------

    for rank, result in enumerate(semantic_results):
        chunk_id = result["chunk_id"]
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id,0) + 1 / (k + rank + 1))
        # chunk_data[chunk_id] = result
        chunk_data[chunk_id] = {**chunk_data.get(chunk_id, {}),**result} # chunk appears in both retrieval methods

    # ----------------------------------------------
    # Process Keyword Ranking
    # ----------------------------------------------

    for rank, result in enumerate(keyword_results):
        chunk_id = result["chunk_id"]
        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id,0)+1 / (k + rank + 1))
        # chunk_data[chunk_id] = result
        chunk_data[chunk_id] = {**chunk_data.get(chunk_id, {}),**result} # chunk appears in both retrieval methods

    # ----------------------------------------------
    # Sort by RRF Score
    # ----------------------------------------------

    sorted_chunks = sorted(rrf_scores.items(),key=lambda x: x[1],reverse=True)


    # ----------------------------------------------
    # Create Final Results
    # ----------------------------------------------

    final_results = []

    for chunk_id, score in sorted_chunks:
        result = chunk_data[chunk_id].copy()
        result["rrf_score"] = score
        final_results.append(
            result
        )
    return final_results
















# -------------------------------------------------------------------------
# GENERATE ANSWER
# -------------------------------------------------------------------------

def generate_answer(query, retrieved_chunks):
    context = ""
    for chunk in retrieved_chunks:
        context += f"""
        Page: {chunk["page"]}
        {chunk["text"]}
        """
    prompt = f"""
                You are a helpful document question answering assistant.

                Answer ONLY using the information provided in the context.

                If the answer cannot be found in the context,
                reply:

                "I could not find the answer in the uploaded document."

                Always mention the page number whenever possible.

                Context:
                {context}

                Question:
                {query}

                Answer:
                """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content":
                "You answer questions only using the retrieved document."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content















# -------------------------------------------------------------------------
# PROCESS PDF  UI
# -------------------------------------------------------------------------

if uploaded_file:

    st.success(f"📁 {uploaded_file.name}")

    with st.spinner("Processing document..."):
        pages_text = extract_text_from_pdf(uploaded_file)
        chunks = create_chunks(pages_text)
        faiss_index = create_faiss_index(chunks)
        vectorizer, document_vectors = create_keyword_index(chunks)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Pages",
        len(pages_text)
    )

    col2.metric(
        "Chunks",
        len(chunks)
    )

    col3.metric(
        "Status",
        "Ready"
    )

    st.divider()
    # -------------------------------------------------

    query = st.text_input(
        "Ask a Question"
    )

    # -------------------------------------------------

    if query:
        with st.spinner(
            "Searching Document..."
        ):
            semantic_results = semantic_retrieval(
                query,
                faiss_index,
                chunks,
                top_k=5
            )

            keyword_results = keyword_retrieval(
                query,
                vectorizer,
                document_vectors,
                chunks,
                top_k=5
            )

            retrieved_chunks = reciprocal_rank_fusion(
                semantic_results,
                keyword_results
            )[:3]

        # -------------------------------------------------

        with st.spinner(
            "Generating Answer..."
        ):
            answer = generate_answer(
                query,
                retrieved_chunks
            )

        # -------------------------------------------------

        st.subheader("Answer")
        st.write(answer)

        # -------------------------------------------------

        st.subheader("Retrieved Chunks")
        for i, chunk in enumerate(
            retrieved_chunks,
            start=1
        ):
            with st.expander(
                f"Chunk {i} | Page {chunk['page']}"
            ):
                st.write(chunk["text"])
                st.write(
                    f"Chunk ID : {chunk['chunk_id']}"
                )
                st.write(
                    f"RRF Score : {chunk['rrf_score']:.5f}"
                )
                if "distance" in chunk:
                    st.write(
                        f"Semantic Distance : {chunk['distance']:.4f}"
                    )

                if "score" in chunk:
                    st.write(
                        f"Keyword Score : {chunk['score']:.4f}"
                    )