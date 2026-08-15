def route_after_evaluation(state):

    # print(state)
    score = state["evaluation"]["context_precision"]

    print("Score :", score)

    if score >= 0.8:
        return "good"

    state["retry_count"] += 1

    return "retry"