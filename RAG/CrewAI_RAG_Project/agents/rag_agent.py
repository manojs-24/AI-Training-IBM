from crewai import Agent

from tools.rag_tool import search_company_documents


def create_rag_agent():

    agent = Agent(

        role="Company Knowledge Specialist",

        goal=(
            "Answer user questions accurately using "
            "the information available in the uploaded "
            "company documents."
        ),

        backstory=(
            "You are an expert company knowledge "
            "specialist. You have access to an internal "
            "document search tool. You must search the "
            "company documents before answering questions "
            "about company policies, procedures, benefits, "
            "rules, or other internal information."
        ),

        tools=[
            search_company_documents
        ],

        verbose=True,

        allow_delegation=False
    )

    return agent