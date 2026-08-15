import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load Environment Variables

load_dotenv()

# Get OpenAI API Key
api_key = os.getenv("OPENAI_API_KEY")

# OpenAI Client

client = OpenAI(
    api_key=api_key
)

models = client.models.list()

# Create a list of model IDs
model_list = sorted([model.id for model in models.data])

print("----------------------Models----------------------")
print("Total models : ", len(models.data))
for model in models.data:
    # if "gpt" in model.id.lower():
    print(model.id)
print("------------------------X-------------------------")

# Streamlit UI

st.set_page_config(
    page_title="OpenAI Chatbot"
)

st.title("🤖 OpenAI Chatbot")

st.subheader("Select a Model")

selected_model = st.selectbox(
    "Choose an OpenAI Model",
    model_list,
    index=model_list.index("gpt-5") if "gpt-5" in model_list else 0
)

st.success(f"Using model: {selected_model}")


# Chat Memory

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display Chat History

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["conten t"])


# User Input

prompt = st.chat_input(
    "Ask me anything..."
)


# Process User Input

if prompt:

    # Save User Message

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    # Display User Message
    with st.chat_message("user"):

        st.write(prompt)


    # Call OpenAI LLM
    # ---------------------------------------

    try:

        response = client.chat.completions.create(

            # OpenAI Model
            model=selected_model,

            # Conversation History
            messages=st.session_state.messages,

            # Controls randomness
            temperature=0.9,

            # Maximum output tokens
            max_tokens=1000
        )


        # ---------------------------------------
        # Extract LLM Response
        # ---------------------------------------

        answer = response.choices[0].message.content


    except Exception as e:

        answer = f"Error:\n\n{e}"


    # ---------------------------------------
    # Save Assistant Response
    # ---------------------------------------

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


    # ---------------------------------------
    # Display Assistant Response
    # ---------------------------------------

    with st.chat_message("assistant"):

        st.write(answer)
