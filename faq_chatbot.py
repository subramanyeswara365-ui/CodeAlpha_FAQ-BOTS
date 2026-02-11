import string
from dataclasses import dataclass
from typing import List, Optional, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class FAQItem:
    question: str
    answer: str


class FAQChatbot:
    """
    Simple FAQ chatbot that:
    - preprocesses text with NLTK (tokenize, lowercase, remove stopwords, lemmatize)
    - converts FAQ questions to TF-IDF vectors
    - matches user questions via cosine similarity
    """

    def __init__(self, faqs: List[FAQItem], similarity_threshold: float = 0.2) -> None:
        if not faqs:
            raise ValueError("FAQ list must not be empty.")

        self.faqs = faqs
        self.similarity_threshold = similarity_threshold
        self._ensure_nltk_resources()

        self._stop_words = set(stopwords.words("english"))
        self._lemmatizer = WordNetLemmatizer()
        self._vectorizer = TfidfVectorizer()

        questions_preprocessed = [self._preprocess_text(faq.question) for faq in self.faqs]
        self._faq_matrix = self._vectorizer.fit_transform(questions_preprocessed)

    @staticmethod
    def _ensure_nltk_resources() -> None:
        """
        Download required NLTK resources if they are not present.
        This runs quickly after the first download because resources are cached.
        """
        try:
            _ = stopwords.words("english")
        except LookupError:
            nltk.download("stopwords")

        try:
            _ = nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt")

        try:
            _ = nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab")

        try:
            _ = nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet")

    def _preprocess_text(self, text: str) -> str:
        """
        Basic NLP preprocessing:
        - lowercase
        - tokenize
        - remove punctuation
        - remove stopwords
        - lemmatize tokens
        Returns a single string with processed tokens joined by spaces.
        """
        text = text.lower()
        tokens = word_tokenize(text)

        tokens_no_punct = [
            token
            for token in tokens
            if token not in string.punctuation
        ]

        tokens_no_stop = [
            token
            for token in tokens_no_punct
            if token not in self._stop_words
        ]

        lemmatized = [self._lemmatizer.lemmatize(tok) for tok in tokens_no_stop]
        return " ".join(lemmatized)

    def get_best_match(
        self, user_question: str
    ) -> Tuple[Optional[FAQItem], float]:
        """
        Return the best matching FAQ item and its cosine similarity score.
        If the best score is below the threshold, returns (None, score).
        """
        if not user_question.strip():
            return None, 0.0

        processed = self._preprocess_text(user_question)
        user_vec = self._vectorizer.transform([processed])

        similarities = cosine_similarity(user_vec, self._faq_matrix)[0]
        best_index = similarities.argmax()
        best_score = float(similarities[best_index])

        if best_score < self.similarity_threshold:
            return None, best_score

        return self.faqs[best_index], best_score


def build_default_chatbot() -> FAQChatbot:
    """
    Build a chatbot with sample FAQs.
    Replace or extend this list with your own topic/product FAQs.
    """
    sample_faqs: List[FAQItem] = [
        FAQItem(
            question="What is this product?",
            answer="This is a demo FAQ chatbot that answers common questions using similarity search."
        ),
        FAQItem(
            question="How does the chatbot work?",
            answer="It preprocesses your question with NLTK, compares it to stored FAQs using TF-IDF and cosine similarity, and returns the closest match."
        ),
        FAQItem(
            question="Can I add my own FAQs?",
            answer="Yes. Edit the 'sample_faqs' list in faq_chatbot.py or load FAQs from a file or database."
        ),
        FAQItem(
            question="What if my question is not in the FAQs?",
            answer="If your question does not closely match any existing FAQ, the chatbot will tell you it does not know the answer."
        ),
    ]

    return FAQChatbot(sample_faqs)


def run_cli_chat() -> None:
    """
    Very simple command-line chat interface.
    Type 'quit' or 'exit' to stop the chat.
    """
    bot = build_default_chatbot()
    print("FAQ Chatbot (type 'quit' or 'exit' to stop)")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break

        faq_item, score = bot.get_best_match(user_input)
        if faq_item is None:
            print("Bot: Sorry, I don't know the answer to that yet.")
        else:
            print(f"Bot: {faq_item.answer} (similarity: {score:.2f})")


if __name__ == "__main__":
    run_cli_chat()

