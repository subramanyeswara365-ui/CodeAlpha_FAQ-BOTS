## FAQ Chatbot (Python, NLTK, TF‑IDF, Cosine Similarity)

This mini-module implements a simple FAQ chatbot in Python:

- **Preprocessing**: uses NLTK to tokenize, clean, remove stopwords, and lemmatize text.
- **Vectorization**: converts FAQ questions to TF‑IDF vectors.
- **Matching**: uses cosine similarity to find the most similar FAQ question to the user's input.
- **Response**: returns the answer of the best-matching FAQ.
- **UI options**: command-line chat loop and an optional Streamlit web UI.

### 1. Installation

From the project root (same folder as `requirements.txt`), install dependencies:

```bash
pip install -r requirements.txt
```

The first run will download a few small NLTK resources (stopwords, punkt, wordnet).

### 2. FAQ Data

The file `FAQ/faq_chatbot.py` contains a sample list of FAQs in `build_default_chatbot()`:

- **To use your own FAQs**, edit the `sample_faqs` list (questions and answers) or load them from a file/database and pass them into `FAQChatbot`.

### 3. Run from the Command Line

From the project root:

```bash
python FAQ/faq_chatbot.py
```

Then type your questions. Use `quit` or `exit` to stop.

### 4. Run the Streamlit Chat UI (optional)

From the project root:

```bash
streamlit run FAQ/faq_chat_ui.py
```

This will start a local web server (by default on `http://localhost:8501`) where you can type questions in a browser.

### 5. How It Works (High-Level)

1. **Preprocess** user question and FAQ questions with NLTK.
2. **Vectorize** them to TF‑IDF vectors with scikit-learn.
3. **Compute** cosine similarity between the user question and all FAQ questions.
4. **Select** the FAQ with the highest similarity score (if above a configurable threshold).
5. **Return** the answer of that FAQ as the chatbot response.

