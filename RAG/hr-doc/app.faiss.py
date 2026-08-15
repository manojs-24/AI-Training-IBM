import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import faiss

# 1 load env

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")


if not api_key:
    st.error("NO API Key found")
    st.stop()


client = OpenAI(api_key=api_key)

# 2. Load Document

with open ("HR_POLICY.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Split DOcuments to chunks

chunks = [
    chunk.strip()
    for chunk in text.split("========================================")
    if chunk.strip()
    ]

# 4. Create embeddings

def create_embeddings(text):
    response = client.embeddings.create(model='text-embedding-3-small', input=text)
    return response.data[0].embedding

# 5 Create embeddings for documents

document_embeddings= []

for chunk in chunks:
    embedding =  create_embeddings(chunk)

    document_embeddings.append(embedding)

# convert to numpy arr

document_embeddings = np.array(document_embeddings).astype("float32")


# 6  Create Faiss index

dimension = document_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(document_embeddings)


# 7 semantic retirval

def retrieve_documents(query, top_k=3):
    query_embeddings = create_embeddings(query)

    query_embedding = np.array([query_embeddings]).astype("float32")

    distance, indices = index.search(query_embedding, top_k)

    retrived_chunks = []

    for i in range(top_k):
        chunk_index = indices[0][i]
        retrived_chunks.append({
            "text" : chunks[chunk_index],
            "distance" : distance[0][i]
        })

    return retrived_chunks



# Generate answer

def generate_answer(query, retrived_chunks):
    context = "\n\n".join(
        chunk['text']
        for chunk in retrived_chunks
    )

    prompt = f""" 
    You are an HR Assistant
    Answer the user's questions using ONLY the information
    provided in the context below.
    If the answer is not available in the context, say that the information is not available in the provided
    HR ploicy document.
    Context: {context}
    User Question:{query}
    Answer:
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role":"system",
                "content" : "You are a helpful HR policy assistant."
            },
            {
                "role" : "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content






# Streamlit UI

st.title("Basic RAG - HR Policy Assistant")

st.write("Ask questions about the company HR Policy")

query = st.text_input("Enter your question : ")


if query:
    #Retrieve Relevent documents
    retrived_chunks = retrieve_documents(query, top_k=3)

    #generate answer
    answer = generate_answer(query, retrived_chunks)

    #display
    st.subheader("Answer")

    st.write(answer)

    with st.expander("View Retrieved Context"):
        for i, chunk in enumerate(retrived_chunks):
            st.write(f"### Chunk", i + 1)
            st.write(chunk["text"])
            st.write(f"Distance : {chunk['distance']:.4f}")