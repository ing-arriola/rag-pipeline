# RAG Pipeline by Jaime Arriola

A **Retrieval-Augmented Generation (RAG)** pipeline that indexes your documents into a vector store and answers questions over them using a large language model. Built with LangChain, Pinecone, Hugging Face embeddings, and Groq for fast inference.

## What is RAG?

RAG combines retrieval (finding relevant chunks from your documents) with generation (using an LLM to produce answers). Instead of relying solely on the model's training data, the system grounds its responses in the content you've indexed—ideal for private docs, knowledge bases, or domain-specific Q&A.

```mermaid
flowchart LR
    subgraph ingest [Ingestion]
        Doc[Documents] --> Load[Load & Split]
        Load --> Embed[Embed]
        Embed --> Store[(Pinecone)]
    end
    subgraph query [Retrieval]
        Q[Question] --> Retriever[Vector Search]
        Store --> Retriever
        Retriever --> Context[Top-K Chunks]
        Context --> Prompt[Prompt + LLM]
        Prompt --> Answer[Answer]
    end
```

## Architecture

| Component | Technology |
|-----------|------------|
| **Document loading** | LangChain `TextLoader` |
| **Chunking** | `RecursiveCharacterTextSplitter` (1000 chars, overlap 0) |
| **Embeddings** | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector store** | Pinecone |
| **LLM** | Groq (Llama 3.3 70B) |

## Prerequisites

- **Python 3.11+**
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- API keys for:
  - [Pinecone](https://www.pinecone.io/) (vector DB)
  - [Groq](https://console.groq.com/) (LLM inference)
  - [Hugging Face](https://huggingface.co/settings/tokens) (embeddings)

## Setup

### 1. Clone and install dependencies

```bash
cd rag-pipeline
uv sync
```

Or with pip:

```bash
pip install -e .
```

### 2. Create a Pinecone index

1. Sign up at [Pinecone](https://www.pinecone.io/) and create an index.
2. Use **384** dimensions for the default `all-MiniLM-L6-v2` embedding model, or match your chosen model's output dimension.
3. Note the index name for the next step.

### 3. Configure environment variables

Copy the example env and fill in your keys:

```bash
cp .env.example .env
```

Required variables in `.env`:

```env
# Required
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_KEY=your_huggingface_token
PINECONE_API_KEY=your_pinecone_api_key
INDEX_NAME=your_pinecone_index_name

# Optional (for LangSmith tracing)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=your_project_name
```

> **Security:** Never commit `.env`. It is listed in `.gitignore`.

## Usage

### Step 1: Ingest documents

Index your text files into Pinecone:

1. Edit `ingestion.py` and set `document_path` to the absolute path of your `.txt` file:

   ```python
   document_path = "/path/to/your/document.txt"
   ```

2. Run ingestion:

   ```bash
   uv run python ingestion.py
   ```

   This will:
   - Load the document
   - Split it into chunks (1000 chars by default)
   - Embed chunks with Hugging Face
   - Upload vectors to Pinecone

### Step 2: Query with retrieval

Run the retrieval script to ask questions over your indexed content:

```bash
uv run python retrieval.py
```

The script demonstrates three modes:

| Mode | Description |
|------|-------------|
| **Option 0** | Raw LLM only (no retrieval) — baseline comparison |
| **Option 1** | Manual retrieval chain (retrieve → format → prompt → generate) |
| **Option 2** | LCEL retrieval chain (LangChain Expression Language) — recommended |

To ask your own questions, change the `query` variable in `retrieval.py`:

```python
query = "Your question here"
```

## Project structure

```
rag-pipeline/
├── ingestion.py      # Load, split, embed, and index documents
├── retrieval.py      # Retrieve and answer questions with Groq
├── pyproject.toml    # Dependencies and project config
├── .env              # API keys (create from .env.example, do not commit)
└── README.md
```

## Customization

### Chunk size and overlap

In `ingestion.py`, adjust `RecursiveCharacterTextSplitter`:

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,   # Larger = more context per chunk, fewer chunks
    chunk_overlap=100  # Overlap reduces boundary cuts
)
```

### Number of retrieved chunks

In `retrieval.py`, change `k` in the retriever:

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})  # Top 5 chunks
```

### Embedding model

The pipeline uses `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). If you switch models, ensure your Pinecone index dimension matches the new model's output size.

### LLM model

In `retrieval.py`, you can switch Groq models:

```python
llm = ChatGroq(
    model="llama-3.3-70b-versatile",  # or llama-3.1-8b-instant, etc.
    api_key=os.getenv("GROQ_API_KEY"),
)
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ImportError` for embeddings | Ensure `langchain-huggingface` is installed: `uv sync` |
| Pinecone dimension mismatch | Recreate the index with the correct dimension for your embedding model |
| Empty or irrelevant answers | Increase `k` in the retriever or tune chunk size/overlap |
| Rate limits | Groq and Hugging Face have limits; add retries or backoff if needed |

## License

See project license if applicable.
