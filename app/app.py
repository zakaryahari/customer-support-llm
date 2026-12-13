"""Small streaming chat client for the local vLLM server."""
import os

import httpx
import streamlit as st
from openai import APIError, OpenAI

SYSTEM_PROMPT = "You are a helpful customer support assistant."

st.set_page_config(page_title="Customer Support", page_icon="💬", layout="centered")
st.title("Customer Support")
st.caption("Your assistant for orders, returns, payments, and account questions.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Support assistant")
    st.write("Start a conversation and describe how we can help.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("AI responses may be inaccurate. Never share passwords or payment details.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("How can we help you today?", max_chars=2000):
    with st.chat_message("user"):
        st.markdown(prompt)
    # Keep the full display history; limit the context sent to the small model.
    history = st.session_state.messages[-6:]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history + [{"role": "user", "content": prompt}]
    try:
        with OpenAI(
            base_url=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.getenv("VLLM_API_KEY", "local"),
            timeout=120.0,
            max_retries=0,
        ) as client:
            with st.chat_message("assistant"):
                with client.chat.completions.create(
                    model=os.getenv("VLLM_MODEL", "customer-support"),
                    messages=messages,
                    temperature=0,
                    max_tokens=128,
                    stream=True,
                ) as stream:
                    answer = ""
                    response = st.empty()
                    for chunk in stream:
                        if chunk.choices:
                            text = chunk.choices[0].delta.content or ""
                            answer += text
                            response.markdown(answer + " ▌")
                    response.markdown(answer)
        if not answer:
            st.warning("The assistant returned an empty answer. Please try again.")
        else:
            st.session_state.messages.extend([
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ])
    except (APIError, httpx.HTTPError) as error:
        if getattr(error, "status_code", None) == 400:
            st.error("This conversation is too long or the request was rejected. Clear it or send a shorter question.")
        else:
            st.error("Cannot complete the response. Check that the model server is running, then try again.")
        st.caption("The incomplete exchange was not saved. You can submit the question again.")
