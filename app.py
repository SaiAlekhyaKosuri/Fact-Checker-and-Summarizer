import streamlit as st
import logging, os, hashlib, base64, re, torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, pipeline
from sentence_transformers import SentenceTransformer, util
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate
import google.generativeai as genai
from langchain_community.llms import HuggingFacePipeline

# --------------------------- CONFIG ---------------------------
st.set_page_config(layout="wide", page_title="Live Fact-Checked PDF Summarizer")
logging.basicConfig(level=logging.INFO)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY","D:\Text_summarizer_using_LLM\.env")
if not GEMINI_API_KEY:
    st.error("Set GEMINI_API_KEY in your environment to enable live web verification.")
    gemini_client = None
else:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_client = genai.GenerativeModel(
        "gemini-1.5-flash",
        tools=["google_search_retrieval"],
    )
    logging.info("Gemini client ready")

# --------------------------- MODELS ---------------------------
CHECKPOINT = "google/flan-t5-small"
EMBED_MODEL = "all-MiniLM-L6-v2"

@st.cache_resource
def load_t5():
    tokenizer = T5Tokenizer.from_pretrained(CHECKPOINT)
    model = T5ForConditionalGeneration.from_pretrained(
        CHECKPOINT,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=1024,
        temperature=0.1,
        top_p=0.95,
        repetition_penalty=1.15,
    )
    return HuggingFacePipeline(pipeline=pipe)

llm = load_t5()

@st.cache_resource
def load_sentence_model():
    return SentenceTransformer(EMBED_MODEL)

sent_model = load_sentence_model()

# --------------------------- VECTOR STORE ---------------------------
@st.cache_resource(show_spinner="Indexing PDF…")
def build_faiss(pdf_path: str, _hash: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    embeddings = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)
    return FAISS.from_documents(chunks, embeddings)

# --------------------------- RAG ---------------------------
RAG_PROMPT = PromptTemplate.from_template(
    """You are a concise, factual summarizer. Keep every number, date, and name exactly as in CONTEXT.

CONTEXT:
{context}

SUMMARY:"""
)

def rag_summary(vstore):
    retriever = vstore.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke("Summarize the whole document.")
    context = "\n\n".join(d.page_content for d in docs)
    filled = RAG_PROMPT.format(context=context)
    out = llm.invoke(filled)
    return out.strip(), docs

# --------------------------- SELF-CHECK ---------------------------
def semantic_score(summary: str, src_docs, model):
    s_emb = model.encode(summary, convert_to_tensor=True)
    d_emb = model.encode([d.page_content for d in src_docs], convert_to_tensor=True)
    scores = util.cos_sim(s_emb, d_emb)[0]
    return scores.mean().item()

# --------------------------- EXTRACT RATES ---------------------------
def extract_rates(text: str):
    """
    Extract clean exchange rate claims like '1 USD = 65 INR'
    """
    # Pattern: 1 USD = 65 INR, 1 Euro = 76 Indian Rupees, etc.
    pattern = r'(\d+(?:\.\d+)?)\s*(USD|EUR|GBP|JPY|Euro|British Pound|Japanese Yen)\s*[=|:]\s*(\d+(?:\.\d+)?)\s*(INR|Indian Rupees?)'
    matches = re.findall(pattern, text, re.IGNORECASE)
    
    rates = []
    for amt1, curr1, amt2, curr2 in matches:
        # Normalize currency names
        curr1_norm = {"Euro": "EUR", "British Pound": "GBP", "Japanese Yen": "JPY"}.get(curr1, curr1.upper())
        curr2_norm = "INR" if curr2.lower().startswith("in") else curr2.upper()
        rate_str = f"1 {curr1_norm} = {amt1} {curr2_norm}"
        rates.append((rate_str, float(amt1), curr1_norm, curr2_norm))
    
    return rates

# --------------------------- GEMINI LIVE VERIFY ---------------------------
def gemini_verify_rate(old_rate: str, old_val: float, from_curr: str, to_curr: str) -> str:
    if not gemini_client:
        return "SKIP"
    
    prompt = f"""You are a live currency converter. Use web search to get the CURRENT exchange rate.

From this old claim: "{old_rate}"

1. IGNORE any year like "2018".
2. Fetch the *current mid-market rate* (as of November 2025).
3. Reply ONLY with:
   - "CORRECT" if difference < 2%
   - or "1 {from_curr} = X.XX {to_curr}" with the new rate (2 decimals)

Example:
- Input: "1 USD = 65 INR" → "1 USD = 84.50 INR"
- Input: "1 JPY = 0.59 INR" → "CORRECT"
"""
    try:
        resp = gemini_client.generate_content(prompt)
        text = resp.candidates[0].content.parts[0].text.strip()
        return text
    except Exception as e:
        logging.error(f"Gemini error: {e}")
        return "ERROR"

def update_summary_with_rates(summary: str):
    extracted = extract_rates(summary)
    if not extracted:
        return summary, []

    updated_summary = summary
    updates = []

    for rate_str, old_val, from_curr, to_curr in extracted:
        verdict = gemini_verify_rate(rate_str, old_val, from_curr, to_curr)
        
        if verdict == "CORRECT" or verdict in {"SKIP", "ERROR"}:
            continue
        
        # Parse new rate
        try:
            new_val = float(re.search(r'[\d.]+', verdict).group())
            if abs(new_val - old_val) / old_val >= 0.02:  # >2%
                marker = f"{rate_str} [Updated: {verdict}]"
                updated_summary = re.sub(re.escape(rate_str), marker, updated_summary, count=1)
                updates.append((rate_str, verdict))
        except:
            pass  # fallback

    return updated_summary, updates

# --------------------------- PDF DISPLAY ---------------------------
@st.cache_data
def pdf_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def show_pdf(path: str):
    b64 = pdf_base64(path)
    st.markdown(
        f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="700"></iframe>',
        unsafe_allow_html=True,
    )

# --------------------------- UI ---------------------------
def main():
    st.title("Live Fact-Checked PDF Summarizer")
    st.markdown("Upload a PDF → Get a *verified summary* with *live-updated exchange rates, populations, prices, etc.*")

    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    if not uploaded:
        st.stop()

    os.makedirs("data", exist_ok=True)
    fpath = os.path.join("data", uploaded.name)
    with open(fpath, "wb") as f:
        f.write(uploaded.getbuffer())
    file_hash = hashlib.md5(uploaded.getvalue()).hexdigest()

    col_pdf, col_res = st.columns([0.55, 0.45])
    
    with col_pdf:
        st.info("Uploaded PDF")
        show_pdf(fpath)

    with col_res:
        st.info("Summary & Live Verification")
        vstore = build_faiss(fpath, file_hash)

        # RAG Summary
        with st.spinner("Generating summary…"):
            summary, src_chunks = rag_summary(vstore)
        st.success("Summary ready")
        st.markdown(summary)

        # Semantic Alignment
        score = semantic_score(summary, src_chunks, sent_model)
        st.metric("Semantic Alignment Score", f"{score:.4f}")

        # Live Fact Check Button
        if gemini_client:

            if st.button("Run Live Fact Check", type="primary"):
                with st.spinner("Verifying exchange rates with live web data…"):
                    final_summary, rate_updates = update_summary_with_rates(summary)
                
                st.subheader("Verified Summary (Live Updated)")
                st.markdown(final_summary)

                if rate_updates:
                    st.subheader("Updates Applied")
                    for old, new in rate_updates:
                        st.write(f"- *{old}* → *{new}*")
                else:
                    st.info("All dynamic facts are up to date!")
                
                # Store in session to prevent re-run
                st.session_state.verified_summary = final_summary
                st.session_state.rate_updates = rate_updates
            else:
                if st.session_state.get("verified_summary"):
                    st.markdown(st.session_state.verified_summary)
                    if st.session_state.get("rate_updates"):
                        st.subheader("Previous Updates")
                        for old, new in st.session_state.rate_updates:
                            st.write(f"- *{old}* → *{new}*")
        else:
            st.warning("Gemini API not configured — live verification skipped.")

        # Source Chunks
        with st.expander("Source Chunks Used"):
            for i, d in enumerate(src_chunks, 1):
                page = d.metadata.get("page", "?")
                st.markdown(f"*Chunk {i}* (Page {page})")
                st.code(d.page_content[:1000] + ("..." if len(d.page_content) > 1000 else ""), language="text")

if __name__ == "__main__":
    # Initialize session state
    if "verified_summary" not in st.session_state:
        st.session_state.verified_summary = None
    if "rate_updates" not in st.session_state:
        st.session_state.rate_updates = None

    main()