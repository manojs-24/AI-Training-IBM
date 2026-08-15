from crewai import Crew, Process, Task

from agents.manager_agent import create_manager_agent
from agents.rag_agent import create_rag_agent
from agents.weather_agent import create_weather_agent
from agents.search_agent import create_search_agent
from agents.qa_agent import create_qa_agent


def build_crew():

    # ==========================================
    # AGENTS
    # ==========================================

    manager = create_manager_agent()

    rag_agent = create_rag_agent()

    weather_agent = create_weather_agent()

    search_agent = create_search_agent()

    qa_agent = create_qa_agent()


    # ==========================================
    # MAIN TASK
    # ==========================================

    support_task = Task(

        description="""
        Handle the following user request:

        {question}

        Analyze the request carefully.

        Delegate the request to the most appropriate
        specialist agent.

        Available specialists:

        1. Company Knowledge Specialist
           - Use for questions about uploaded documents
             and company information.

        2. Weather Specialist
           - Use for current weather questions.

        3. Web Research Specialist
           - Use when current external information
             is required.

        After the specialist produces an answer,
        ensure that the final response is accurate,
        relevant and complete.
        """,

        expected_output="""
        A clear, accurate and relevant final answer
        to the user's request.
        """,

        agent=manager
    )


    # ==========================================
    # CREW
    # ==========================================

    crew = Crew(

        agents=[
            manager,
            rag_agent,
            weather_agent,
            search_agent,
            qa_agent
        ],

        tasks=[
            support_task
        ],

        process=Process.hierarchical,

        manager_agent=manager,

        verbose=True
    )

    return crew