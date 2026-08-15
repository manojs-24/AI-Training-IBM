import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.title("📝 Todo App")

st.divider()

# ------------------------
# Add Todo
# ------------------------

st.subheader("Add Todo")

title = st.text_input("Todo Title")

if st.button("Add Todo"):

    if title:

        response = requests.post(
            f"{API_URL}/todos",
            json={
                "title": title
            }
        )

        if response.status_code == 200:
            st.success("Todo Added")

        else:
            st.error("Failed")

st.divider()

# ------------------------
# Show Todos
# ------------------------

st.subheader("Todo List")

response = requests.get(f"{API_URL}/todos")

todos = response.json()

for todo in todos:

    col1, col2, col3 = st.columns([6,2,2])

    with col1:

        st.write(todo["title"])

    with col2:

        completed = st.checkbox(
            "Done",
            value=todo["completed"],
            key=todo["id"]
        )

        if completed != todo["completed"]:

            requests.put(

                f"{API_URL}/todos/{todo['id']}",

                json={
                    "title": todo["title"],
                    "completed": completed
                }
            )

            st.rerun()

    with col3:

        if st.button(
            "Delete",
            key=f"delete_{todo['id']}"
        ):

            requests.delete(
                f"{API_URL}/todos/{todo['id']}"
            )

            st.rerun()