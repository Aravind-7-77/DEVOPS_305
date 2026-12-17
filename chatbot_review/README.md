# NLP Knowledge Assistant

A polished, locally run knowledge assistant built using **Python, Flask, NLTK, scikit-learn, and SQLite**. Designed for college project demonstrations and viva reviews, NLP Knowledge Assistant answers queries on Natural Language Processing (NLP), Artificial Intelligence (AI), and Machine Learning (ML), classifies user intents, handles contextual follow-ups, and remembers conversation context. It uses no paid AI APIs.

---

## 📁 Project Folder Structure

```text
chatbot_review/
├── app.py                     # Flask web server routes & RESTful JSON API
├── db.py                      # SQLite3 database schema, queries, and memory management
├── train.py                   # Standalone training script for Intent Classifier (Logistic Regression)
├── requirements.txt           # Project Python dependencies
├── README.md                  # Project documentation, setup guide, and review script
├── data/
│   ├── knowledge_base.json    # 31 curated AI/ML/NLP topics with 3 questions, answer, example, related
│   ├── small_talk.json        # Small talk categories (greeting, how_are_you, who_are_you, thanks, bye)
│   └── intents.json           # Labeled training dataset across 6 intent classes
├── models/
│   └── intent_model.joblib    # Serialized scikit-learn Logistic Regression + TF-IDF pipeline
├── nlp/
│   ├── __init__.py            # NLP package initialization
│   ├── preprocess.py          # NLTK cleaning, tokenization, stop-words, and lemmatization
│   ├── intent.py              # ML intent prediction (probabilities & top-3 ranking)
│   ├── retrieval.py           # Subword char_wb TF-IDF vectorizer + Cosine Similarity matching
│   └── pipeline.py            # End-to-end coordinator (process_message for Chat and Workflow)
├── static/
│   ├── app.js                 # Frontend interactions (chat, workflow cards, history, dark mode)
│   └── style.css              # Custom CSS design system, dark/light themes, animations (no CDNs)
├── train_assistant.py         # Admin knowledge editing and intent retraining support
├── tests/
│   └── test_train_module.py   # Train Assistant and compatibility tests
└── templates/
    └── index.html             # Single-page web application with 5 distinct tab views
```

---

## 🛠️ Tech Stack & Architecture

- **Backend:** Python 3.10+, Flask
- **Text Preprocessing:** NLTK (`word_tokenize`, `stopwords`, `WordNetLemmatizer`)
- **Intent Recognition:** scikit-learn `LogisticRegression` over `TfidfVectorizer` (unigrams + bigrams)
- **Knowledge Retrieval:** scikit-learn `TfidfVectorizer(analyzer='char_wb')` + `cosine_similarity`
- **Database / Memory:** SQLite3 (`chatbot.db`) tracking sessions, messages, and user profile state
- **Frontend:** Semantic HTML5, Vanilla CSS, ES6 JavaScript (100% offline, zero external CDN dependencies)

---

## 🚀 Setup & Execution Guide

### 1. Create and Activate Virtual Environment
Open your terminal inside the project directory:

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Required Dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify NLTK Data Packages
The system automatically checks and downloads NLTK packages on first run. To manually pre-download them:
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### 4. Train the Intent Classification Model
Train the model, view evaluation accuracy, and generate the confusion matrix:
```bash
python train.py
```
*Output: Displays test accuracy (~75–100%), classification report per class, and a formatted ASCII confusion matrix before saving to `models/intent_model.joblib`.*

### 5. Launch the Web Application
```bash
python app.py
```
Run this in VS Code's integrated terminal rather than as a detached/background process. The Flask reloader is disabled so the server stays in that terminal's process; closing VS Code stops it. You can also stop it at any time with `Ctrl+C`.

Open your browser and navigate to:
```
http://127.0.0.1:5000
```
On first visit, create a username and password. Accounts are stored in the local SQLite database and passwords are hashed; each account has separate chat history. Sign in with that account on later visits.

For sessions that should remain valid after restarting the server, set a stable `APP_SECRET_KEY` environment variable before launch. If it is not set, the app generates a temporary key at startup.

---

## 🖥️ The 6 Application Screens

1. **💬 Chat Tab:**
   - Message bubbles with user alignment, timestamps, and typing indicators.
   - Detected intent badge and confidence score on every bot response.
   - 4 quick-question chips for instant testing.
   - "New Chat" session button.

2. **🔬 Text Processing (Workflow View) Tab:**
   - Live 10-stage vertical timeline revealed with staggered CSS animations:
     1. Original input
     2. Cleaned text
     3. Tokens
     4. After stop-word removal
     5. Lemmas
     6. TF-IDF top terms with weights
     7. Intent with top-3 confidence bars
     8. Best matched knowledge question with cosine similarity score
     9. Final generated response
     10. SQLite database persistence state
   - Standalone sentence inspector box to test any phrase without saving to chat history.

3. **📜 History Tab:**
   - Real-time statistics: Total Conversations, Total Messages, Most Asked Topic.
   - Search box to filter conversations by keyword.
   - Grouped conversations by date.
   - Click to inspect full conversation transcript modal; single delete and clear-all actions.

4. **📊 Analytics Tab:**
   - Conversation and message totals, unanswered query count, and unanswered rate.
   - A 14-day line chart of daily user questions and unanswered questions.
   - Most frequently queried topics and detected intent distribution, counted from user messages.
   - Frequently unanswered questions to help identify knowledge-base improvement opportunities.
   - Refreshable, user-scoped metrics from the existing SQLite interaction records. Use History to inspect transcripts.

5. **ℹ️ About & Domain Tab:**
   - Project problem statement, domain overview (AI vs ML vs NLP).
   - Module breakdown cards.
   - Pure HTML/CSS system architecture diagram.
   - Editable project team section (Student name, Roll number, Guide).
   - Limitations and future scope (dense embeddings, generative LLMs).

6. **🧠 Train Assistant Tab (admin only):**
   - Switch between separate Knowledge Base List and Add / Edit Knowledge tabs.
   - Add, edit, search, and delete knowledge-base entries.
   - Review frequent unanswered questions, then create answers for them or dismiss them.
   - Add or remove intent examples and explicitly retrain the Logistic Regression model.
   - See validation accuracy, weighted precision, recall, F1-score, and a confusion matrix from the stratified hold-out split.
   - View the confusion matrix from the last successful retraining run after reopening the tab.
   - Test a question with the existing dry-run processing API without adding it to chat history.

### Train Assistant Admin Access

The Train Assistant API requires the `X-Admin-Password` request header. For a local demonstration, the fallback password is `admin123`. Set a different password before starting the Flask server when the app may be reachable by anyone else:

```powershell
$env:ADMIN_PASSWORD = "choose-a-strong-local-password"
python app.py
```

The UI asks for the password when opening Train Assistant and retains it for the browser session only. Chat and Text Processing remain available without admin authentication. This simple password gate is intended for local project demonstrations, not as production-grade authentication; do not expose the development Flask server to an untrusted network.

### Usage Analytics API

| Endpoint | Purpose |
|---|---|
| `GET /api/stats?user_id=<id>` | Return user-scoped conversation/message totals, frequent topics and intents, unanswered query count/rate, and frequent unanswered questions. |

### Train Assistant API

| Endpoint | Purpose |
|---|---|
| `GET /api/kb` | List knowledge-base entries with stable IDs. |
| `POST /api/kb` | Validate and add a knowledge-base entry. |
| `PUT /api/kb/<id>` | Edit an entry. |
| `DELETE /api/kb/<id>` | Delete an entry. |
| `GET /api/unanswered` | List unanswered user questions grouped by text and frequency, plus sample everyday questions for trying the training workflow. |
| `POST /api/unanswered/dismiss` | Hide a question from the unanswered list. |
| `GET /api/intents` | List intent example sentences. |
| `POST /api/intents/<tag>/examples` | Add an intent example. |
| `DELETE /api/intents/<tag>/examples` | Remove the example in the JSON request body. |
| `POST /api/retrain` | Retrain the model and return the stratified validation metrics. |
| `GET /api/train_status` | Return the last successful training metrics and timestamp. |

All endpoints in this table require the `X-Admin-Password` header. Knowledge-base saves use an atomic file replacement and rebuild the in-memory retrieval index immediately. Intent edits update `data/intents.json` but do not affect chat predictions until Retrain model completes successfully. Precision, recall, and F1-score are weighted averages over the stratified 80/20 validation split.

The retraining response and saved training status also include the ordered intent labels, validation confusion matrix, and number of validation examples. The matrix describes held-out labeled examples, not unverified live chat messages.

### Train Assistant Demo

1. Ask Chat a question outside the knowledge base, or use one of the sample everyday questions in Train Assistant.
2. Open Train Assistant, enter `admin123` (unless `ADMIN_PASSWORD` was customized), and select **Add answer** for that question.
3. Provide a new topic, at least three question variations, an answer, an example, and an existing related topic; then save.
4. Ask the same question in Chat. The updated retrieval index should answer it without a server restart.
5. Add an example to an intent, click **Retrain Model**, and review the reported validation metrics.

Run the Train Assistant tests from the project folder with:

```powershell
python -m unittest discover -s tests -v
```

For exact data to enter in Train Assistant, with step-by-step instructions for adding knowledge, training intents, and testing the results, see [DATASET_AND_DEMO_GUIDE.md](./DATASET_AND_DEMO_GUIDE.md).

For a copy-ready prompt containing verified project details and instructions for preparing a complete academic report, see [PROJECT_REPORT_PREPARATION_PROMPT.md](./PROJECT_REPORT_PREPARATION_PROMPT.md).

---

## 🎬 8-Message Demo Script for College Review

Follow this exact sequence during your review demonstration to showcase all key features:

| Step | User Message | What It Demonstrates | Expected Bot Behavior |
| :--- | :--- | :--- | :--- |
| **1** | `Hello` | **Intent: Greeting** | Warm greeting welcoming the user and explaining its capabilities. Intent badge shows `GREETING`. |
| **2** | `My name is Alex` | **Memory: Profile Extraction** | Bot extracts user's name: *"Nice to meet you, Alex! I have remembered your name."* |
| **3** | `What is NLP?` | **Domain Retrieval (TF-IDF + Cosine)** | Exact matching against knowledge base. Returns definition, real-world Google Translate example, and suggests related topic (`Tokenization`). Stores `NLP` in memory. |
| **4** | `Give an example` | **Contextual Follow-up** | Uses `last_topic` from SQLite memory: continues on `Natural Language Processing`, providing an in-depth breakdown. |
| **5** | `What did I ask before?` | **Memory Query from SQLite** | Queries database and lists past user questions: `1. "Give an example"`, `2. "What is NLP?"`, `3. "My name is Alex"`. |
| **6** | `how do transfrormers attenshun work` | **Typo & Spelling Tolerance** | Notice typos (*transfrormers*, *attenshun*). Subword `char_wb` TF-IDF correctly matches `Transformers and Attention` with > 60% similarity. |
| **7** | `How do I bake a chocolate cake?` | **Out-of-Scope Fallback (< 0.3 Sim)** | Detects similarity below 30% threshold. Bot replies it is unsure, suggests the 2 closest AI topics, and flags the message as unanswered in history. |
| **8** | `Goodbye` | **Intent: Goodbye** | Friendly sign-off message wishing success in project review. |

*After message 6, click the **Text Processing** tab to show the reviewers the exact 10-step timeline for that query!*

---

## 🎓 Review & Viva Q&A Cheat Sheet

1. **Why use TF-IDF and Cosine Similarity instead of simple keyword matching?**
   *Keyword `if/else` matching is brittle—it fails if words appear in a different order or if extra words are added. TF-IDF computes directional vector angles in multi-dimensional space, capturing vocabulary importance regardless of word order or document length.*

2. **Why use subword character n-grams (`char_wb`)?**
   *Standard word-level vectorizers fail when a user makes a typo (e.g. "attenshun"). Character n-grams break words into overlapping 2-to-4 character chunks (`att`, `tte`, `ten`), ensuring the query vector still shares significant cosine overlap with the correct dictionary entry.*

3. **Why Logistic Regression for Intent Classification?**
   *Logistic Regression is computationally lightweight, operates instantaneously on CPU, and yields transparent Softmax probabilities (`predict_proba`) so confidence scores can be directly verified and explained mathematically.*

4. **How does conversation memory function without external services?**
   *A local SQLite database stores user sessions and profile records. When a user declares their name or asks a domain question, the system commits `user_name` and `last_topic` to the database, allowing follow-ups and memory questions to query recent SQLite records.*
