import streamlit as st

from rag import NOT_FOUND, RAGChatbot

st.set_page_config(page_title="College FAQ Chatbot")
st.title("Northbridge College FAQ Chatbot")
st.caption("Answers come only from the college FAQ dataset.")


@st.cache_resource(show_spinner="Loading dataset and building index...")
def get_bot():
    return RAGChatbot()


def show_sources(sources):
    with st.expander("Retrieved sources"):
        for s in sources:
            st.markdown(f"**Row {s['id']}** (similarity {s['score']:.2f})")
            st.text(s["text"])


bot = get_bot()
top_k = st.sidebar.slider("Records to retrieve (top-k)", 1, 8, 4)
st.sidebar.write(f"Records indexed: {len(bot.df)}")
if st.sidebar.button("Clear chat"):
    st.session_state.history = []

history = st.session_state.setdefault("history", [])
for item in history:
    st.chat_message("user").write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        if item["sources"]:
            show_sources(item["sources"])

if question := st.chat_input("Ask a question about the college"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            answer, sources = bot.ask(question, top_k)
        except Exception as e:
            st.error(f"Could not get an answer: {e}")
        else:
            if NOT_FOUND in answer:
                sources = []
            st.write(answer)
            if sources:
                show_sources(sources)
            history.append({"question": question, "answer": answer, "sources": sources})
