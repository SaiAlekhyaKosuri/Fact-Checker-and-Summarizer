# 🔍 Live Fact-Checked PDF Summarizer — Gemini Edition

**A powerful Streamlit app that turns any PDF into a comprehensive, AI-generated summary that is automatically extracted, fact-checked, and corrected in real-time using Google Gemini.**

Upload a PDF → Get an intelligent RAG summary → Gemini extracts every verifiable claim → Live fact-checking → Auto-generated **Verified Summary** with corrections for outdated or wrong information.

---

## ✨ Key Features

- **📄 Side-by-side PDF Viewer** – Original document always visible
- **🧠 Enhanced RAG Summary** – High-quality summary using Flan-T5 + vector search (preserves all numbers, dates, names exactly)
- **🔍 Intelligent Claim Extraction** – Gemini extracts complete, standalone factual claims (not fragments)
- **⚡ Real-time Fact Checking** – Uses Gemini with optional Google Search grounding
- **🎯 Verified Summary Generation** – Automatically applies corrections and produces a final trustworthy summary
- **📊 Rich Verification Dashboard** – Shows Correct / Updated / Contradicted / Unverifiable claims with metrics
- **📈 Semantic Alignment Score** – Measures how faithful the summary is to the source document
- **💾 Smart Caching** – Vector store and models are cached for speed
- **🪟 Windows-Friendly** – Automatically uses FAISS (if available) or falls back to Chroma

---

## 🛠 Tech Stack

- **Frontend**: Streamlit
- **LLM**: Google Gemini (`gemini-2.5-flash`) + Hugging Face `google/flan-t5-base`
- **Embeddings**: `all-MiniLM-L6-v2` (SentenceTransformers)
- **Vector Store**: FAISS (preferred) / Chroma (fallback)
- **Document Loader**: LangChain PyPDFLoader + RecursiveCharacterTextSplitter
- **Others**: Torch, dotenv, Sentence-Transformers, LangChain

---

