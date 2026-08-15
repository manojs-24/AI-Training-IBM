from langchain_core.runnables.base import RunnableSerializable


from typing import Any


from langchain_core.messages.ai import AIMessage


from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query rewriting assistant. "
            "Rewrite the user's question to improve document retrieval. "
            "Use the conversation history to avoid re-asking things already answered.",
        ),
        MessagesPlaceholder(variable_name="conversation_history"),
        ("human", "{question}"),
    ]
)

rewrite_chain: RunnableSerializable[dict[str, Any], AIMessage] = rewrite_prompt | llm


def query_agent(state):

    rewritten = rewrite_chain.invoke(
        {
            "question": state["question"],
            "conversation_history": state["conversation_history"],
        }
    )

    state["question"] = rewritten.content

    return state