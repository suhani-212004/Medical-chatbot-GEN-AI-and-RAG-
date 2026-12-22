# RAG-Based Medical Chatbot

A Retrieval-Augmented Generation (RAG) medical question-answering chatbot built with **LangChain**, **Pinecone**, **Hugging Face Sentence Transformers**, **Ollama (Llama 3)**, and **Flask**. It answers user questions grounded strictly in a local medical reference PDF (`data/Medical_book.pdf`) to reduce hallucinations and keep answers concise.

---

## Problem Statement

General-purpose Large Language Models (LLMs) often:
- **Hallucinate** plausible-sounding but incorrect medical information when answering without reference material.
- Lack **traceability** to a specific, curated source document.
- Require **expensive cloud APIs** or send sensitive queries to external providers.

**Solution:** This project implements an end-to-end **RAG pipeline** over a medical reference book stored in `data/Medical_book.pdf`. Instead of asking an LLM to answer solely from parametric memory, the system retrieves the most semantically relevant passages from a **Pinecone** vector database and passes them as context to a **local Llama 3 model (via Ollama)** with strict grounding instructions.

---

## How the RAG & Generative AI Pipeline Works

```mermaid
flowchart LR
    subgraph Ingestion ["Offline Indexing (store_index.py)"]
        A["data/Medical_book.pdf"] --> B["DirectoryLoader + PyPDFLoader"]
        B --> C["filter_to_minimal_docs (keep source metadata)"]
        C --> D["RecursiveCharacterTextSplitter (chunk_size=500, overlap=20)"]
        D --> E["all-MiniLM-L6-v2 (384-dim embeddings)"]
        E --> F[("Pinecone Index: medical-chatbot")]
    end

    subgraph Runtime ["Online Q&A (app.py)"]
        U["User Query (Flask POST /get)"] --> R["Similarity Retriever (top k=3)"]
        F --> R
        R --> P["ChatPromptTemplate (system_prompt + context)"]
        P --> L["ChatOllama (llama3, temp=0)"]
        L --> O["Concise Answer (max 3 sentences)"]
    end
```

### 1. Data Ingestion (`src/helper.py` → `load_pdf_file`, `filter_to_minimal_docs`)
- Uses LangChain's `DirectoryLoader` with `glob="*.pdf"` and `PyPDFLoader` to load `data/Medical_book.pdf` page by page into `Document` objects.
- `filter_to_minimal_docs()` strips extra PDF metadata and retains only `{"source": <file_path>}` alongside each document's `page_content`, keeping stored vectors lightweight and clean.

### 2. Text Chunking (`src/helper.py` → `text_split`)
- Splits extracted documents using `RecursiveCharacterTextSplitter`:
  - `chunk_size = 500` characters
  - `chunk_overlap = 20` characters
- **Why this matters:** Chunking keeps each passage small enough for precise semantic retrieval and prompt limits, while the 20-character overlap helps prevent sentences or medical concepts from being cut off cleanly at chunk boundaries.

### 3. Embeddings & Vector Storage (`store_index.py`, `src/helper.py`)
- Uses `HuggingFaceEmbeddings` with **`sentence-transformers/all-MiniLM-L6-v2`**, which converts each text chunk into a **384-dimensional dense vector**.
- Connects to **Pinecone** (`ServerlessSpec`, AWS `us-east-1`) and ensures the index **`medical-chatbot`** exists with:
  - `dimension = 384` (matching `all-MiniLM-L6-v2`)
  - `metric = "cosine"` (cosine similarity for semantic search)
- Uploads all chunk embeddings via `PineconeVectorStore.from_documents()`.

### 4. Retrieval, Prompting & Generative AI (`app.py`, `src/prompt.py`)
- **Semantic Retrieval:** On each question, `docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})` embeds the query and retrieves the **top 3** most relevant chunks from Pinecone.
- **Prompt Engineering (`src/prompt.py`):** Uses a `ChatPromptTemplate` combining a system prompt and the user input (`{input}`). The system prompt instructs the assistant to:
  - Answer strictly using the retrieved `{context}`.
  - Explicitly state that it does not know if the answer isn't supported by the context.
  - Keep responses concise (**3 sentences maximum**).
- **Local LLM Generation:** Uses **`ChatOllama(model="llama3", temperature=0)`** from `langchain_ollama`. Setting `temperature=0` makes generation deterministic and focused on factual accuracy rather than creative variation.
- **RAG Chain Orchestration:**
  - `create_stuff_documents_chain(chatModel, prompt)` injects ("stuffs") the retrieved chunks into the prompt's `{context}` placeholder.
  - `create_retrieval_chain(retriever, question_answer_chain)` ties retrieval and generation into a single callable pipeline (`rag_chain.invoke({"input": msg})`).

---

## Tech Stack

| Layer | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10 | Core backend & pipeline scripts |
| **RAG Orchestration** | `langchain` (`0.3.26`), `langchain-community` (`0.3.26`) | Document loaders, text splitting, prompts, RAG chains |
| **LLM (Generation)** | **Ollama** (`llama3`) via `langchain-ollama` | Local LLM inference (`temperature=0`) |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (`sentence-transformers==4.1.0`) | 384-dimensional text embeddings |
| **Vector Database** | **Pinecone** (`langchain-pinecone==0.2.8`) | Serverless vector storage & cosine similarity search |
| **PDF Parsing** | `pypdf` (`5.6.1`) | Extracting text from `data/Medical_book.pdf` |
| **Web Backend** | **Flask** (`3.1.1`) | Serves UI (`GET /`) and chat API (`POST /get`) |
| **Frontend** | HTML, CSS, Bootstrap 4, jQuery (AJAX), Font Awesome | Interactive chat interface (`templates/chat.html`, `static/style.css`) |
| **Environment Config** | `python-dotenv` (`1.1.0`) | Loads API keys from `.env` |
| **Container & CI/CD** | Docker, GitHub Actions, AWS ECR & EC2 | Containerized build and deployment workflow |

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── cicd.yaml        # GitHub Actions CI/CD pipeline (AWS ECR & EC2)
├── data/
│   └── Medical_book.pdf     # Source medical knowledge base PDF (~16 MB)
├── research/
│   └── trials.ipynb         # Experimentation & prototyping notebook
├── src/
│   ├── __init__.py
│   ├── helper.py            # PDF loading, metadata filtering, chunking & embeddings
│   └── prompt.py            # System prompt for grounded medical Q&A
├── static/
│   └── style.css            # Styling for the chat UI
├── templates/
│   └── chat.html            # Frontend chat interface (Bootstrap + jQuery AJAX)
├── .gitignore
├── app.py                   # Flask server & live RAG query pipeline (port 5000)
├── Dockerfile               # Docker image definition (Python 3.10 slim)
├── LICENSE
├── README.md
├── requirements.txt         # Python dependencies
├── setup.py                 # Editable package metadata (medical_chatbot)
├── store_index.py           # One-time ingestion script: PDF -> chunks -> Pinecone
└── template.sh              # Helper script to scaffold directories/files
```

---

## Getting Started (Local Setup)

### 1. Create & activate a Python environment
```bash
conda create -n medibot python=3.10 -y
conda activate medibot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
pip install langchain-ollama
```
*(See [Known Configuration Notes](#known-configuration-notes) regarding `langchain-ollama`.)*

### 3. Pull and run the local Llama 3 model with Ollama
Install [Ollama](https://ollama.com/), then pull the model used in `app.py`:
```bash
ollama pull llama3
```

### 4. Configure environment variables
Create a `.env` file in the project root:
```ini
PINECONE_API_KEY="your_pinecone_api_key"
OPENAI_API_KEY="optional_placeholder_if_needed"
```

### 5. Build and populate the Pinecone vector index
Run the offline ingestion script once to load, chunk, embed, and upload `data/Medical_book.pdf` to Pinecone:
```bash
python store_index.py
```

### 6. Start the Flask web app
```bash
python app.py
```
Open your browser at **`http://localhost:5000`** to start chatting.

---

## Deployment (Docker & AWS CI/CD)

The repository includes a [`Dockerfile`](Dockerfile) and a GitHub Actions workflow ([`.github/workflows/cicd.yaml`](.github/workflows/cicd.yaml)) structured for AWS deployment:
1. **CI (`Continuous-Integration`):** Builds the Docker image and pushes it to **Amazon ECR**.
2. **CD (`Continuous-Deployment`):** Runs on a self-hosted **EC2** runner to pull and start the container.

Required GitHub Actions Secrets referenced in `cicd.yaml`:
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_DEFAULT_REGION`
- `ECR_REPO`
- `PINECONE_API_KEY`
- `OPENAI_API_KEY`

---

## Known Configuration Notes

- **`langchain-ollama` dependency:** `app.py` imports `ChatOllama` from `langchain_ollama`, which is not currently listed in `requirements.txt` (whereas `langchain-openai` is listed from an earlier setup). Install `langchain-ollama` separately when running locally.
- **Unused `OPENAI_API_KEY` in `store_index.py`:** `store_index.py` reads and re-sets `os.environ["OPENAI_API_KEY"]` even though it uses Hugging Face embeddings and never calls OpenAI. Ensure a value is present in `.env` (or remove those two lines) to avoid a `TypeError` when `OPENAI_API_KEY` is unset.
- **Port mismatch in CI/CD:** `app.py` runs Flask on port **`5000`**, while `.github/workflows/cicd.yaml` maps `-p 8080:8080` and passes `OPENAI_API_KEY` rather than configuring an Ollama endpoint.

---

## Disclaimer

This chatbot is built for **educational and informational purposes only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider with any medical questions.

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
