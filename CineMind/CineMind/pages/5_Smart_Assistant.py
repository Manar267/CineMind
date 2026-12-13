"""Smart Assistant: deterministic, data-grounded question answering."""
from __future__ import annotations

import streamlit as st

from src.app_ui import footer, load_service
from src.assistant import SmartAssistant, assistant_mode

st.set_page_config(page_title="CineMind - Smart Assistant", page_icon="💬", layout="wide")
service = load_service()
if service is None:
    st.stop()

st.title("💬 Smart Assistant")
st.caption("Answers are computed from the project's own data and models. Nothing is generated.")

st.info(
    f"**Active mode: {assistant_mode()}.** "
    "This build uses a deterministic intent matcher over the project's computed outputs, so it "
    "works offline with no API key and cannot invent a number. If a question does not match a "
    "supported intent, the assistant says so instead of guessing."
)

assistant = SmartAssistant(service)

if "messages" not in st.session_state:
    st.session_state.messages = []

st.write("**Try one of these:**")
example_cols = st.columns(3)
for i, example in enumerate(assistant.SUPPORTED[:9]):
    if example_cols[i % 3].button(example, key=f"ex_{i}"):
        st.session_state.pending = example

question = st.chat_input("Ask about the data, a film, a user, a segment or a model")
if "pending" in st.session_state:
    question = st.session_state.pop("pending")

if question:
    answer = assistant.answer(question)
    st.session_state.messages.append(("user", question, None, None))
    st.session_state.messages.append(("assistant", answer.text, answer.data, answer.evidence))

for role, text, data, evidence in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(text)
        if data is not None and len(data):
            st.dataframe(data, hide_index=True, use_container_width=True)
        if evidence:
            st.caption(f"Source: {evidence}")

st.divider()
with st.expander("What this assistant can answer, and why it cannot answer everything"):
    st.markdown(
        "Supported question families:\n"
        + "\n".join(f"- {item}" for item in assistant.SUPPORTED)
    )
    st.markdown(
        "The assistant matches keywords to an intent, then calls the same service functions the "
        "other pages use. It has no language model, so it will not answer questions outside these "
        "families. That is a deliberate trade: a grounded refusal is more useful in a viva than a "
        "fluent sentence with an invented number."
    )
footer()
