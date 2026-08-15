import os
from openai import OpenAI
import chromadb
from pypdf import PdfReader

# -------------------------------
# Setup
# -------------------------------
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# Step 1: Load PDF
# -------------------------------
def load_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# -------------------------------
# Step 2: Chunk Text
# -------------------------------
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# -------------------------------
# Step 3: Create Embeddings
# -------------------------------
def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

# -------------------------------
# Step 4: Store in ChromaDB
# -------------------------------
def create_vector_db(chunks):
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="rag_demo")

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        collection.add(
            ids=[str(i)],
            embeddings=[embedding],
            documents=[chunk]
        )

    return collection

# -------------------------------
# Step 5: Retrieve Relevant Docs
# -------------------------------
def retrieve(query, collection, top_k=3):
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results["documents"][0]
        # Print retrieved chunks
    print("\nRetrieved Chunks:\n" + "-"*50)
    for i, doc in enumerate(docs):
        print(f"\nChunk {i+1}:\n{doc[:300]}...")  # show first 300 chars

    return docs

# -------------------------------
# Step 6: Generate Answer
# -------------------------------
def generate_answer(query, context_docs):
    context = "\n\n".join(context_docs)

    prompt = f"""
You are a helpful assistant.
Answer the question based ONLY on the context below.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content

