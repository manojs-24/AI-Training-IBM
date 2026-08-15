# Plan: Implement ChatPromptTemplate + MessagesPlaceholder (Conversation History)

## Top-Level Overview

**Goal:** Introduce `ChatPromptTemplate` with `MessagesPlaceholder` for conversation history across the RAG pipeline. The project currently uses raw f-string prompts in `query_agent.py` and `answer_agent.py` — neither use structured message types nor track conversation turns.

**Confirmed Design Decisions:**
- After each answer, append **both** `HumanMessage(original raw question)` and `AIMessage(answer)` to history — natural dialogue representation.
- History **resets** when a new PDF is uploaded — each document gets a fresh conversation context.

**Scope:**
1. Add a `conversation_history` field (list of `BaseMessage`) to `AgentState` in `state.py`.
2. Refactor `query_agent.py` to use a `ChatPromptTemplate` + `MessagesPlaceholder` so the history-aware question rewriter knows prior turns.
3. Refactor `answer_agent.py` to use a `ChatPromptTemplate` + `MessagesPlaceholder` so the answer generator receives the full conversation context.
4. Update `app.py` to persist conversation history in Streamlit session state, reset it on new PDF upload, and pass it on every graph invocation.

**Non-goals:**
- Changing the graph topology, evaluation logic, routing, or retrieval logic.
- Replacing the RAGAS evaluation setup.
- Adding a new UI library or changing the Streamlit layout significantly.

---

## Sub-Tasks

---

### Sub-Task 1 — Extend AgentState with `conversation_history`

**Intent:**  
Add a `conversation_history` field to `AgentState` so every graph node can read and append to a shared list of `HumanMessage` / `AIMessage` objects. This is the foundation all other sub-tasks depend on.

**Expected Outcomes:**
- `state.py` imports `BaseMessage` from `langchain_core.messages`.
- `AgentState` has a new `conversation_history: List[BaseMessage]` field.
- No other files are broken by this change (TypedDict fields are optional on invocation when `total=False` is used or a default is supplied at call site).

**Todo List:**
1. Open `state.py`.
2. Add `from langchain_core.messages import BaseMessage` to the imports.
3. Add `conversation_history: List[BaseMessage]` field to `AgentState`.

**Relevant Context:**
- File: `state.py` — `AgentState` TypedDict at line 5.
- `langchain_core.messages.BaseMessage` is the common base for `HumanMessage` and `AIMessage`; both are already available from `langchain-core` (already a transitive dependency).

**Status:** [ ] pending

---

### Sub-Task 2 — Refactor `query_agent.py` with ChatPromptTemplate + MessagesPlaceholder

**Intent:**  
Replace the raw f-string prompt in `query_agent` with a structured `ChatPromptTemplate` that includes:
- A `SystemMessage` explaining the rewriting task.
- A `MessagesPlaceholder` that injects the conversation history so the rewriter can contextualise the question.
- A final `HumanMessage` carrying the current raw question.

This teaches the rewriter to avoid re-asking things the user already answered.

**Expected Outcomes:**
- `query_agent.py` imports `ChatPromptTemplate`, `MessagesPlaceholder`.
- The prompt is built declaratively via `ChatPromptTemplate.from_messages(...)`.
- The chain is `prompt | llm` (LCEL pipe syntax).
- `state["conversation_history"]` is passed as the `MessagesPlaceholder` variable.
- The rewritten question is still stored in `state["question"]`.

**Todo List:**
1. Add imports: `ChatPromptTemplate`, `MessagesPlaceholder` from `langchain_core.prompts`.
2. Define the `ChatPromptTemplate` with:
   - System message: instructions to rewrite for retrieval, using conversation history to avoid redundancy.
   - `MessagesPlaceholder(variable_name="conversation_history")`.
   - Human message: `{question}`.
3. Build an LCEL chain: `rewrite_prompt | llm`.
4. Invoke the chain with `{"question": ..., "conversation_history": state["conversation_history"]}`.
5. Store `response.content` back in `state["question"]`.

**Relevant Context:**
- File: `agents/query_agent.py` — `query_agent()` function, lines 8–21.
- Pattern reference (from user request):
  ```python
  ChatPromptTemplate.from_messages([
      ("system", "..."),
      MessagesPlaceholder(variable_name="conversation_history"),
      ("human", "{question}"),
  ])
  ```

**Status:** [ ] pending

---

### Sub-Task 3 — Refactor `answer_agent.py` with ChatPromptTemplate + MessagesPlaceholder

**Intent:**  
Replace the raw f-string prompt in `answer_agent` with a structured `ChatPromptTemplate` that includes:
- A `SystemMessage` scoping the assistant to the document context.
- A `MessagesPlaceholder` for conversation history so the answer is coherent across turns.
- A `HumanMessage` carrying the current question and retrieved context.

This is the primary location where the reference pattern from the user request is most impactful — the answer generator gains awareness of the full dialogue.

**Expected Outcomes:**
- `answer_agent.py` imports `ChatPromptTemplate`, `MessagesPlaceholder`.
- Prompt is structured with system + history placeholder + human (context + question).
- Chain uses LCEL: `answer_prompt | llm`.
- `state["conversation_history"]` is passed as the `MessagesPlaceholder` variable.
- After the answer is generated, a `HumanMessage` (original question) and an `AIMessage` (the generated answer) are **appended** to `state["conversation_history"]` so subsequent turns are aware of them.

**Todo List:**
1. Add imports: `ChatPromptTemplate`, `MessagesPlaceholder` from `langchain_core.prompts`; `HumanMessage`, `AIMessage` from `langchain_core.messages`.
2. Define the `ChatPromptTemplate` with:
   - System message: instructs the assistant to answer from context only and use history to avoid repeating.
   - `MessagesPlaceholder(variable_name="conversation_history")`.
   - Human message: combines retrieved context + current question into a single structured message.
3. Build LCEL chain: `answer_prompt | llm`.
4. Invoke chain with `{"context": ..., "question": ..., "conversation_history": state["conversation_history"]}`.
5. Store `response.content` in `state["answer"]`.
6. Append `HumanMessage(content=original_question)` and `AIMessage(content=response.content)` to `state["conversation_history"]`.

**Relevant Context:**
- File: `agents/answer_agent.py` — `answer_agent()` function, lines 8–30.
- The original question (before rewriting) should be saved before `query_agent` mutates `state["question"]`; this is handled when `app.py` preserves the raw user input separately (Sub-Task 4).
- The history update happens in `answer_agent` because it is the last generation step before evaluation.

**Status:** [ ] pending

---

### Sub-Task 4 — Update `app.py` to persist and thread conversation history

**Intent:**  
Wire conversation history into the Streamlit session so it survives across multiple user queries within the same session. Pass the history into each graph invocation and initialise the new `conversation_history` state field to an empty list on first call.

**Expected Outcomes:**
- `st.session_state.conversation_history` is initialised as `[]` on first load.
- Each `graph.invoke(...)` call includes `"conversation_history": st.session_state.conversation_history`.
- After each invocation, `st.session_state.conversation_history` is replaced with the updated history returned in `result["conversation_history"]`.
- A "Clear History" button allows the user to reset the conversation.
- The UI displays the conversation history so the user can see accumulated turns.

**Todo List:**
1. Add `from langchain_core.messages import HumanMessage, AIMessage` import (for reference/display).
2. Initialise `st.session_state.conversation_history = []` whenever a new PDF is uploaded (reset on upload — each document gets a fresh context). Guard subsequent runs with `if "conversation_history" not in st.session_state`.
3. Pass `"conversation_history": st.session_state.conversation_history` in the `graph.invoke({...})` call.
4. After invocation, update `st.session_state.conversation_history = result["conversation_history"]`.
5. Add a "Clear History" button that resets `st.session_state.conversation_history = []`.
6. Add a collapsible `st.expander("Conversation History")` section that iterates over `st.session_state.conversation_history` and displays each message role + content.

**Relevant Context:**
- File: `app.py` — `graph.invoke(...)` call at lines 56–65, result display at lines 67–78.
- Streamlit session state persists across reruns within the same browser tab.
- The history list grows with each Q&A turn; the "Clear" button resets it without requiring a page reload.

**Status:** [ ] pending

---

## Implementation Order

```
Sub-Task 1 (state.py)
       ↓
Sub-Task 2 (query_agent.py)   ←─ reads conversation_history from state
       ↓
Sub-Task 3 (answer_agent.py)  ←─ reads + appends to conversation_history
       ↓
Sub-Task 4 (app.py)           ←─ seeds and persists conversation_history
```

Each sub-task is independently reviewable. State changes in Sub-Task 1 unlock Sub-Tasks 2 and 3. Sub-Task 4 connects everything end-to-end.
