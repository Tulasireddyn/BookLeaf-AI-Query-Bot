# 📖 BookLeaf AI Query Bot & Identity Unification System

This project is an autonomous customer query support bot and unified identity resolution engine built for **BookLeaf Publishing**. It is powered by local LLM models using **Ollama** and orchestrated via **LangChain (Python)**, with a **Streamlit** user interface.

## 🛠️ Tech Stack
- **LLM**: Ollama (`llama3.2` for intent classification, RAG answering, and identity fallback verification)
- **Embeddings**: Ollama (`nomic-embed-text` for semantic text embeddings)
- **Vector Database**: ChromaDB (stores company policy, packages, writing challenge FAQs, and dashboard login rules)
- **Primary Database**: SQLite (mocks the Supabase author registry with fields such as book title, live date, royalty status, ISBN, and add-on status)
- **Identity Matching**: RapidFuzz (fuzzy text ratio and token-set matching) + LLM fallback
- **User Interface**: Streamlit (featuring channel simulators, preset test flows, diagnostic panel, and database/log viewer)
- **Logging**: SQLite table with automated text-file fallback when the DB is offline.

---

## 📁 Project Structure
```text
bookleaf-bot/
├── data/
│   ├── mock_authors.db        # SQLite mock of Supabase
│   ├── chroma_store/          # Chroma Vector database folder
│   └── fallback_logs.txt      # Log file fallback when DB is down
├── src/
│   ├── db.py                  # DB schema, queries, seeds & offline simulation
│   ├── rag.py                 # RAG pipeline with ChromaDB indexing & nomic-embed-text
│   ├── classifier.py          # Intent classification with Ollama llama3.2
│   ├── identity.py            # User Identity Unification System (Fuzzy + LLM fallback)
│   ├── responder.py           # Core agent orchestrator, fallback logic & formatting
│   └── logger.py              # Log wrapper interface
├── app.py                     # Streamlit application entrypoint
├── requirements.txt           # Python package requirements
├── knowledge_base.txt         # Raw company policy & FAQ documents
└── README.md                  # This documentation file
```

---

## ⚙️ Setup and Installation

### 1. Prerequisites
- **Python**: version 3.11.x
- **Ollama**: Download and install from [ollama.com](https://ollama.com).
- Ensure the required models are pulled in Ollama:
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```

### 2. Install Dependencies
Initialize your virtual environment and install the required packages:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Web Application
Start the Streamlit application:
```bash
streamlit run app.py
```
This will open the application in your browser (typically at `http://localhost:8501`).

---

## 💡 Key Architectural Details

### 1. User Identity Unification System (`src/identity.py`)
Authors contact support across multiple channels (Email, WhatsApp, Instagram) using varied names/handles. The unifier reconciles contacts as follows:
- **Direct Matching**: Exact lookup on normalized fields (lowercase emails, digit-only WhatsApp numbers, stripped `@` Instagram handles).
- **Fuzzy Matching (`rapidfuzz`)**: Computes name token-set ratio between the user's handle/name and database attributes (Author Name, Username, Email Prefix). Matches $\ge 85\%$ are auto-resolved.
- **LLM Verification Fallback**: Ambiguous matches (similarity $45\% - 85\%$) trigger an evaluation request to `llama3.2`. The LLM compares abbreviation, email patterns, and context and outputs a JSON match verdict, confidence score, and reasoning.
- **Verification Threshold**: Confirmed matches with overall confidence $< 80\%$ (or unmatched identities) are marked as `requires_verification` and flagged for manual human hand-off.

### 2. Error Handling & Fallbacks
- **Database Offline State**: In `src/db.py`, a database failure simulator is implemented. If the DB is down:
  1. The bot logs the event to a text file fallback (`data/fallback_logs.txt`).
  2. The system intercepts the error and routes the query to the **RAG Vector database** to see if any general company policy can help.
  3. The bot informs the user that systems are offline and that a human support ticket has been registered.
- **Multiple Matches**: If an author's name returns multiple distinct accounts (e.g. two authors named "Sara J."), the system flags a safety escalation to prevent private data leaks.
- **Low Confidence RAG**: FAQ replies generated through RAG with confidence scores $< 80\%$ are flagged and escalated to a human agent while showing the best-guess answer.
