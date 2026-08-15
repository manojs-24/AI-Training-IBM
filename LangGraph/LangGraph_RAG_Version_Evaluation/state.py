from typing import TypedDict, List, Dict
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):

    # User Question
    question: str

    # Retrieved Chunks
    documents: List[Document]

    # Final Answer
    answer: str

    # Evaluation Scores
    evaluation: Dict

    # Retry mechanism
    retry_count: int

    # Original user question before query rewriter mutates it
    original_question: str

    # Conversation history (HumanMessage / AIMessage turns)
    conversation_history: List[BaseMessage]
