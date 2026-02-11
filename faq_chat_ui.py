import streamlit as st

from faq_chatbot import build_default_chatbot


def main() -> None:
    st.set_page_config(page_title="FAQ Chatbot", page_icon="❓")
    st.title("FAQ Chatbot for Common Questions")
    st.write(
        "Ask a question related to the available FAQs. "
        "The chatbot will find the most similar question and show its answer."
    )

    bot = build_default_chatbot()

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.text_input("Your question", placeholder="Type your question here...")
    if st.button("Ask") and question.strip():
        faq_item, score = bot.get_best_match(question)

        if faq_item is None:
            answer_text = "Sorry, I don't know the answer to that yet."
        else:
            answer_text = faq_item.answer

        st.session_state.history.append(
            {
                "question": question,
                "answer": answer_text,
                "score": score,
            }
        )

    if st.session_state.history:
        st.subheader("Conversation")
        for entry in reversed(st.session_state.history):
            st.markdown(f"**You:** {entry['question']}")
            st.markdown(f"**Bot:** {entry['answer']}")
            st.caption(f"Similarity score: {entry['score']:.2f}")
            st.markdown("---")


if __name__ == "__main__":
    main()

