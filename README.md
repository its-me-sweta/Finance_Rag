# 📈 FinanceRAG: AI-Powered Financial Q&A

Ask questions about your financial documents using Retrieval-Augmented Generation (RAG). Upload PDFs or text files, and get accurate answers grounded in your documents — powered by LangChain, OpenAI, and FAISS.

---

## 🚀 Features

- **PDF & TXT support** — upload annual reports, filings, or any financial document
- **Semantic search** — finds the most relevant sections, not just keyword matches
- **Source citations** — every answer shows which document chunks were used
- **Persistent index** — save your vector store to disk and reload without re-embedding
- **Model choice** — switch between `gpt-3.5-turbo` (fast & cheap) and `gpt-4` (more accurate)
- **Streamlit UI** — clean browser interface with sidebar controls

---

## 🏗️ How It Works

```
PDF/TXT → Chunks → OpenAI Embeddings → FAISS Index
                                              ↓
User Question → Embedding → Similarity Search → Top 3 Chunks → GPT → Answer
```

1. Documents are split into overlapping chunks (~1000 characters each)
2. Each chunk is converted to a 1536-dimension vector via OpenAI embeddings
3. Vectors are stored in a local FAISS index
4. At query time, the question is embedded and the 3 most similar chunks are retrieved
5. GPT generates an answer using only those retrieved chunks as context

---

## 📦 Installation

### 1. Clone the repo

```bash
git clone https://github.com/its-me-sweta/Finance_Rag.git
cd finance_rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate       # macOS/Linux
venv\Scripts\activate          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your OpenAI API key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...your-key-here...
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🖥️ Usage

1. **Initialize Pipeline** — click the button in the sidebar to load the models
2. **Upload Documents** — drag in one or more PDF or TXT files
3. **Process Documents** — click to chunk, embed, and index them
4. **Ask Questions** — type any question about your documents and click "Get Answer"

To reuse a previously processed index, click **Load Existing Index** instead of re-uploading files.

---

## ⚙️ Configuration

| Setting          | Default         | Description                           |
| ---------------- | --------------- | ------------------------------------- |
| Model            | `gpt-3.5-turbo` | LLM used for answer generation        |
| Chunk Size       | `1000` chars    | Size of each document chunk           |
| Chunk Overlap    | `200` chars     | Overlap between adjacent chunks       |
| Retrieved Chunks | `3`             | Number of chunks passed to GPT        |
| Index Path       | `faiss_index/`  | Local directory for saved FAISS index |

---

## 📁 Project Structure

```
finance_rag/
├── app.py              # Streamlit UI
├── rag_pipeline.py     # Core RAG logic (load, chunk, embed, query)
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed)
├── faiss_index/        # Saved vector index (created at runtime)
└── temp_uploads/       # Temporary file storage (created at runtime)
```

---

## 💰 API Cost Estimate

| Operation            | Cost                   |
| -------------------- | ---------------------- |
| Embedding (indexing) | ~$0.02 per 1M tokens   |
| GPT-3.5-turbo query  | ~$0.002 per query      |
| GPT-4 query          | ~$0.02–$0.06 per query |

A typical 10-page PDF costs under $0.01 to index.

---

## 🛠️ Tech Stack

| Library               | Version | Purpose                             |
| --------------------- | ------- | ----------------------------------- |
| `langchain`           | 0.2.16  | RAG orchestration                   |
| `langchain-community` | 0.2.16  | Document loaders, FAISS integration |
| `langchain-openai`    | 0.2.5   | OpenAI embeddings & chat            |
| `openai`              | 1.43.0  | OpenAI API client                   |
| `faiss-cpu`           | 1.8.0   | Vector similarity search            |
| `streamlit`           | 1.38.0  | Web interface                       |
| `pypdf`               | 4.3.1   | PDF parsing                         |
| `python-dotenv`       | 1.0.1   | Environment variable management     |
| `tiktoken`            | 0.7.0   | Token counting                      |

---

## 📝 Example Questions

- What was the total revenue in 2023?
- What are the main profit margins?
- Who is the CEO and what is their strategy?
- What risks are mentioned in the report?
- How did operating expenses change year over year?

---

Built with ❤️ using LangChain, OpenAI, and Streamlit.
