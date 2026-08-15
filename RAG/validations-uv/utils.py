import os
import re
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
import chromadb
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=api_key)
chroma_client = chromadb.Client()

chroma_client = chromadb.Client()



# -------------------------------
# 3. CATEGORY RULES
# -------------------------------
CATEGORY_RULES = {
    "HR": ["leave","salary","employee","attendance","holiday","recruitment","performance","promotion","benefits","payroll"],
    "Finance": ["expense","reimbursement","budget","invoice","payment","tax","finance","financial","accounts","purchase"],
    "IT": ["software","hardware","password","security","network","laptop","system","vpn","database","technical"],
    "Legal": ["contract","agreement","compliance","law","legal","policy","regulation","clause","copyright","license"]
}

# -------------------------------
# 4. CATEGORY DETECTION
# -------------------------------
def detect_category_rule_based(query):
    query = query.lower()
    category_scores = {cat: sum(1 for kw in kws if kw in query) for cat, kws in CATEGORY_RULES.items()}
    best_category = max(category_scores, key=category_scores.get)
    return best_category if category_scores[best_category] > 0 else "All"


#-------------------------------
# 5. PDF TEXT EXTRACTION
# -------------------------------
def extract_text_from_pdf(pdf_file):
    pdf_reader = PdfReader(pdf_file)
    pages_text = []
    for page_number, page in enumerate(pdf_reader.pages):
        text = page.extract_text()
        if text:
            pages_text.append({"page": page_number + 1, "text": text})
    return pages_text

# -------------------------------
# 6. CHUNKING
# -------------------------------
def create_chunks(pages_text, filename, category, chunk_size=500, chunk_overlap=100):
    chunks = []
    for page in pages_text:
        text = page["text"]
        page_number = page["page"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append({
                    "id": len(chunks),
                    "text": chunk_text,
                    "page": page_number,
                    "filename": filename,
                    "category": category
                })
            start = end - chunk_overlap
    return chunks

# -------------------------------
# 7. EMBEDDINGS
# -------------------------------
def create_embedding(text):
    response = client.embeddings.create(model="text-embedding-3-small", input=text)
    return response.data[0].embedding

# -------------------------------
# 8. CHROMADB COLLECTION
# -------------------------------
def create_chroma_collection(chunks, collection_name="rag_demo"):
    collection = chroma_client.create_collection(name=collection_name)
    for chunk in chunks:
        embedding = create_embedding(chunk["text"])
        collection.add(
            ids=[str(chunk["id"])],
            embeddings=[embedding],
            documents=[chunk["text"]],
            metadatas=[{
                "page": chunk["page"],
                "filename": chunk["filename"],
                "category": chunk["category"]
            }]
        )
    return collection

# -------------------------------
# 9. BM25 INDEX
# -------------------------------
def tokenize_text(text):
    return re.findall(r"\b\w+\b", text.lower())

def create_bm25_index(chunks):
    tokenized_documents = [tokenize_text(chunk["text"]) for chunk in chunks]
    return BM25Okapi(tokenized_documents)

# -------------------------------
# 10. FILTER CHUNKS
# -------------------------------
def filter_chunks_by_category(chunks, category):
    return chunks if category == "All" else [chunk for chunk in chunks if chunk["category"] == category]

# -------------------------------
# 11. SEMANTIC SEARCH (ChromaDB)
# -------------------------------
def semantic_retrieval(query, collection, top_k=10):
    query_embedding = create_embedding(query)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "page": results["metadatas"][0][i]["page"],
            "filename": results["metadatas"][0][i]["filename"],
            "category": results["metadatas"][0][i]["category"],
            "distance": None
        })
    return retrieved

# -------------------------------
# 12. BM25 SEARCH
# -------------------------------
def keyword_retrieval(query, bm25, chunks, top_k=10):
    tokenized_query = tokenize_text(query)
    scores = bm25.get_scores(tokenized_query)
    top_indices = np.argsort(scores)[-min(top_k, len(chunks)):][::-1]
    results = []
    for index in top_indices:
        results.append({
            "chunk_id": chunks[index]["id"],
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "filename": chunks[index]["filename"],
            "category": chunks[index]["category"],
            "bm25_score": float(scores[index])
        })
    return results

# -------------------------------
# 13. RRF
# -------------------------------
def reciprocal_rank_fusion(semantic_results, keyword_results, k=60):
    rrf_scores, chunk_data = {}, {}
    for rank, result in enumerate(semantic_results):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0) + 1/(k+rank+1)
        chunk_data[cid] = result
    for rank, result in enumerate(keyword_results):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0) + 1/(k+rank+1)
        chunk_data[cid] = result
    sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    final_results = []
    for cid, score in sorted_chunks:
        result = chunk_data[cid].copy()
        result["rrf_score"] = score
        final_results.append(result)
    return final_results

# -------------------------------
# 14. GENERATE ANSWER
# -------------------------------
def generate_answer(query, retrieved_chunks):
    context = ""
    for chunk in retrieved_chunks:
        context += f"""
Source:
Document: {chunk["filename"]}
Category: {chunk["category"]}
Page: {chunk["page"]}

Content:
{chunk["text"]}
"""
    prompt = f"""
You are a helpful document question-answering assistant.
Answer the user's question using ONLY the information in the provided context.
Do not use outside knowledge.
If the answer cannot be found in the context, say:
"I could not find the answer in the uploaded documents."
Always mention the source document and page number when possible.

Context:
{context}

User Question:
{query}

Answer:
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer using only the retrieved document context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )
    return response.choices[0].message.content
