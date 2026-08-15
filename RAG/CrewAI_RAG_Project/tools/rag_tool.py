from crewai.tools import tool


# This will be set from app.py
_vectorstore_manager = None


def set_vectorstore_manager(manager):
    global _vectorstore_manager
    _vectorstore_manager = manager


@tool("search_company_documents")
def search_company_documents(question: str) -> str:
    """
    Search the uploaded company documents using
    the Chroma vector store and return relevant
    document chunks.
    """

    if _vectorstore_manager is None:
        return "Vector store has not been initialized."

    documents = _vectorstore_manager.retrieve(
        question,
        k=3
    )

    if not documents:
        return "No relevant documents were found."

    results = []

    for i, doc in enumerate(documents, start=1):

        content = doc.page_content

        page = doc.metadata.get(
            "page",
            "Unknown"
        )

        results.append(
            f"""
--- Document Chunk {i} ---

Page: {page}

Content:
{content}
"""
        )

    return "\n".join(results)