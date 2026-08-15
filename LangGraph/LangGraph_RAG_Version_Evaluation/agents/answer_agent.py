from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. "
            "Answer the user's question using ONLY the provided context. "
            "Use the conversation history to avoid repeating information already given.",
        ),
        MessagesPlaceholder(variable_name="conversation_history"),
        (
            "human",
            "Context:\n\n{context}\n\nQuestion:\n\n{question}",
        ),
    ]
)

answer_chain = answer_prompt | llm


def answer_agent(state):

    # Preserve original question (before query rewriter may have mutated it)
    original_question = state.get("original_question", state["question"])

    context = "\n\n".join(
        doc.page_content
        for doc in state["documents"]
    )

    response = answer_chain.invoke(
        {
            "context": context,
            "question": state["question"],
            "conversation_history": state["conversation_history"],
        }
    )

    state["answer"] = response.content

    # Append this turn to conversation history
    state["conversation_history"] = list(state["conversation_history"]) + [
        HumanMessage(content=original_question),
        AIMessage(content=response.content),
    ]

    return state