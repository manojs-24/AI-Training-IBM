import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
import pandas as pd
import json
import requests
from guardrails_semantic import (
    run_input_guardrails,
    check_query_cache,
    save_query_cache,
    mask_response,
    mask_pii
)

# --------------------------------------
# load env
# --------------------------------------

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
sarvam_api_key = os.getenv("SARVAM_API_KEY")

if not openai_api_key:
    st.error("NO API Key found")
    st.stop()

client = OpenAI(api_key=openai_api_key)



# --------------------------------------
# saravam url and header
# --------------------------------------

SARVAM_URL = "https://api.sarvam.ai/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {sarvam_api_key}",
    "Content-Type": "application/json"
}

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"

HEADERS2 = {
    "api-subscription-key": sarvam_api_key
}



# --------------------------------------
# load data to json and find troubles
# --------------------------------------

df = pd.read_csv("Complaint_Dataset.csv")
json_data = df.to_json(orient="records", indent=4)
# print(json_data)
troubles = df["Trouble"].dropna().unique().tolist()
# print("Torubles : ", troubles)
# print("Torubles length : ", len(troubles))


# -----------------------------------
# Fetch Matching Rows
# -----------------------------------

def get_complaint_details(trouble_list: list[str], df: pd.DataFrame):
    return df[df["Trouble"].isin(trouble_list)]







# -----------------------------------
# openai  - complaint classifier
# -----------------------------------

def classify_complaint(user_query: str, troubles: list[str]) -> dict:

    prompt = f"""
You are an expert telecom customer complaint classifier.

Available Trouble Categories:

{json.dumps(troubles, indent=2)}

Customer Complaint:
"{user_query}"

Rules:
1. Match ONLY from the available Trouble Categories.
2. Multiple matches are allowed.
3. If nothing matches return success=false.
4. Return ONLY JSON.

Example:

{{
    "success": true,
    "trouble": [
        "Network issue",
        "Slow internet"
    ]
}}

OR

{{
    "success": false,
    "trouble": []
}}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    print(response.usage)

    try:
        return json.loads(response.choices[0].message.content)
    except:
        return {
            "success": False,
            "trouble": []
        }





# -----------------------------------
# sarvam api  - generate response
# -----------------------------------


def generate_customer_response(user_query: str, complaint_details: list[dict]) -> str:

    prompt = f"""
You are a professional telecom customer support assistant.

Customer Complaint:
{user_query}

Complaint Information:
{json.dumps(complaint_details, indent=2)}

Instructions:
- Reply naturally.
- Match the language of the customer.
- Match the customer's tone.
- Be empathetic.
- Use ONLY the information provided and solution ONLY form the Complaint Information.
- Do not invent any policy or solution.
- Do not mention JSON or internal fields.
- If multiple complaint records exist, combine them into one response.
"""

    payload = {
        "model": "sarvam-105b",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.5,
        "reasoning_effort" : None
    }

    response = requests.post(
        SARVAM_URL,
        headers=HEADERS,
        json=payload
    )

    response.raise_for_status()

    print(response.json()["usage"])

    return response.json()["choices"][0]["message"]["content"]








# -----------------------------------
# streamlit ui
# -----------------------------------

if "query" not in st.session_state:
    st.session_state.query = ""

if "language" not in st.session_state:
    st.session_state.language = "None"

st.set_page_config(page_title="Complaint Classifier")

st.title("🤖 AI Assisted Customer Support")


# AUDIO

audio = st.audio_input("Record your complaint")


if audio:
    st.audio(audio)
    files = {
        "file": (
            audio.name,
            audio,
            audio.type
        )
    }
    response = requests.post(
        "https://api.sarvam.ai/speech-to-text",
        headers={
            "api-subscription-key": sarvam_api_key
        },
        files=files
    )
    if response.status_code == 200:
        result = response.json()
        st.session_state.query = result["transcript"]
        st.session_state.language = result.get(
            "language_code",
            "Unknown"
        )
        st.success("Speech converted successfully!")
    else:
        st.error(response.text)


st.write("**Detected Language:**", st.session_state.language)

# Text
st.text_area(
    "Describe your issue",
    key="query"
)

if st.button("Submit Issue"):

    query = st.session_state.query

    masked_query = mask_pii(query)

    print("Masekd Query :", masked_query)

# 1. Guardrails
    status, message = run_input_guardrails(masked_query)
    if not status:
        st.error(message)
        st.stop()

# 2. Cache
    cache_hit, cache_result = check_query_cache(masked_query)
    if cache_hit:
        st.success("Response served from Semantic Cache")
        st.subheader("Trouble Category")
        for trouble in cache_result["trouble"]:
            st.write(f"👉 {trouble}")
        st.markdown("### 🤖 Customer Support")
        st.write(cache_result["answer"])
        st.stop()

# 3. No cache
    question_embedding = cache_result

# 4. Classify
    with st.spinner("Classifying..."):
        result = classify_complaint(masked_query, troubles)

# 5. Generate response
    if result["success"]:

        st.success("Solution for query")
        st.subheader("Trouble category")

        for trouble in result["trouble"]:
            st.write(f"👉 {trouble}")

        details = get_complaint_details(result["trouble"], df)

        response = generate_customer_response(
            masked_query,
            details.to_dict(orient="records")
        )

        st.markdown("### 🤖 Customer Support")
        masked_response = mask_response(response)
        st.write(masked_response)
        save_query_cache(
            question=masked_query,
            embedding=question_embedding,
            trouble=result["trouble"],
            details=details.to_dict(orient="records"),
            answer=masked_response
        )

    else:
        st.error(
            "No matching Trouble category found. Please escalate this agent to a human support agent."
        )