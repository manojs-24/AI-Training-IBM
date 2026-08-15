from ragas_utils import evaluate_answer


def evaluation_agent(state):

    question = state["question"]

    answer = state["answer"]

    documents = state["documents"]

    scores = evaluate_answer(
        question,
        answer,
        documents,
    )

    state["evaluation"] = scores
    
    if scores["context_precision"] < 0.8 :
        state["retry_count"] += 1

    return state