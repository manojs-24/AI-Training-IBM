from crewai import Task


def create_rag_task(agent):

    task = Task(

        description="""
        Answer the following user question:

        {question}

        You MUST search the company documents using
        the search_company_documents tool before
        producing your answer.

        Use the retrieved information as the primary
        source of truth.

        If the documents do not contain enough
        information to answer the question, clearly
        state that the information was not found
        in the uploaded documents.

        Do not invent company policies or facts.
        """,

        expected_output="""
        A clear and accurate answer to the user's
        question based on the retrieved company
        documents.

        The response should:
        - Directly answer the question
        - Use information from the documents
        - Avoid hallucinating information
        - Mention when information is unavailable
        """,

        agent=agent
    )

    return task