import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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

# 4. Create TF-IDF VEctors

vectorizer = TfidfVectorizer(stop_words="english")

documents_vectors = vectorizer.fit_transform(chunks)

# 5 Retrieve Revelent Docs

def retrieve_documents(query, top_k=3):
    # Convert query into TF - IDF vector
    query_vector =vectorizer.transform([query])
    # Calculate similarity
    similarites = cosine_similarity(query_vector, documents_vectors)[0]

    top_indices = similarites.argsort()[-top_k:][::-1]

    retrieved_chunks = []

    for index in top_indices:
        retrieved_chunks.append({
            'text': chunks[index],
            'score': similarites[index]
        })

    return retrieved_chunks

# 6 generate answer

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
        temperature=0.7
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
            st.write(f"Similarity Score : {chunk['score']:.4f}")