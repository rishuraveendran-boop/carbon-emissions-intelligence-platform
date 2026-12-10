import streamlit as st

from common import ORIGIN, annual_flags, country_year, engine, forecaster, note
from assistant import EXAMPLES, Assistant

st.title("Assistant")
st.caption("Ask about emissions, forecasts, anomalies and scenarios. Answers come only from this "
           "platform's data and models.")


@st.cache_resource(show_spinner="Preparing the assistant...")
def bot():
    return Assistant(country_year(), forecaster(), engine(), annual_flags(), origin=ORIGIN)


a = bot()
if "chat" not in st.session_state:
    st.session_state.chat = []

with st.sidebar:
    st.markdown("##### Try asking")
    for i, ex in enumerate(EXAMPLES):
        if st.button(ex, key=f"ex{i}", width="stretch"):
            st.session_state.pending = ex
    if st.session_state.chat and st.button("Clear conversation", width="stretch"):
        st.session_state.chat = []
        st.rerun()

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("table") is not None:
            st.dataframe(msg["table"], width="stretch")

question = st.chat_input("e.g. What if India reaches 50% low-carbon energy by 2035?")
question = question or st.session_state.pop("pending", None)

if question:
    st.session_state.chat.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    ans = a.answer(question)
    st.session_state.chat.append({"role": "assistant", "text": ans.text, "table": ans.table})
    with st.chat_message("assistant"):
        st.markdown(ans.text)
        if ans.table is not None:
            st.dataframe(ans.table, width="stretch")

if not st.session_state.chat:
    note("This assistant is rule-based: it recognises question types (rankings, comparisons, "
         "changes over time, forecasts, model explanations, anomalies, scenarios, carbon cost, "
         "model accuracy) and runs the same analysis the dashboards use. It does not use a "
         "language model and will tell you when a question is outside what it can answer.")
