# app.py
import streamlit as st
import logging
import os
import hashlib
import base64
import re
import torch
import json
from typing import List, Tuple, Dict
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from sentence_transformers import SentenceTransformer, util
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

# Vector store: try FAISS, otherwise use Chroma (Windows-friendly)
try:
    from langchain_community.vectorstores import FAISS as LC_FAISS
    VECTOR_BACKEND = "faiss"
except Exception:
    from langchain_community.vectorstores import Chroma as LC_Chroma
    VECTOR_BACKEND = "chroma"

from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_core.prompts import PromptTemplate
import google.generativeai as genai
from langchain_community.llms import HuggingFacePipeline

# --------------------------- CONFIG ---------------------------
st.set_page_config(layout="wide", page_title="Live Fact-Checked PDF Summarizer")
logging.basicConfig(level=logging.INFO)

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY","D:\LLM_final_code\.venv")
use_grounding = False

if not GEMINI_API_KEY:
    st.warning("Gemini API key not found. Live verification will be disabled. Set GEMINI_API_KEY in .env file.")
    gemini_client = None
else:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        # Use Gemini 1.5 Flash which supports google_search_retrieval
        gemini_client = genai.GenerativeModel("gemini-2.5-flash")
        
        # Test if grounding is available
        try:
            test_resp = gemini_client.generate_content(
                "Test",
                tools='google_search_retrieval'
            )
            use_grounding = True
            logging.info("Gemini client ready with Google Search grounding")
        except Exception as e:
            error_str = str(e).lower()
            if "unknown field" in error_str or "not supported" in error_str:
                use_grounding = False
                logging.info("Gemini client ready (grounding not available)")
            else:
                raise e
                
    except Exception as e:
        logging.error(f"Failed to initialize Gemini client: {e}")
        gemini_client = None
        use_grounding = False

# --------------------------- MODELS ---------------------------
CHECKPOINT = "google/flan-t5-base"
EMBED_MODEL = "all-MiniLM-L6-v2"

@st.cache_resource
def load_t5():
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        CHECKPOINT,
        device_map="auto" if torch.cuda.is_available() else None,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.1,
        top_p=0.95,
        repetition_penalty=1.1,
    )
    return HuggingFacePipeline(pipeline=pipe)

llm = load_t5()

@st.cache_resource
def load_sentence_model():
    return SentenceTransformer(EMBED_MODEL)

sent_model = load_sentence_model()
embeddings = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)

# --------------------------- VECTOR STORE ---------------------------
@st.cache_resource(show_spinner="Indexing PDF…")
def build_vectorstore(pdf_path: str, _hash: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    
    if VECTOR_BACKEND == "faiss":
        return LC_FAISS.from_documents(chunks, embeddings)
    else:
        return LC_Chroma.from_documents(chunks, embeddings)

# --------------------------- IMPROVED RAG SUMMARY ---------------------------
IMPROVED_RAG_PROMPT = PromptTemplate.from_template(
    """You are an expert document summarizer. Create a comprehensive, well-structured summary from the CONTEXT below.

Requirements:
- Preserve ALL specific numbers, dates, names, locations, and measurements EXACTLY as written
- Organize information logically with clear topic flow
- Include key findings, conclusions, and important details
- Use complete sentences in paragraph form
- Aim for 8-12 sentences covering the main points thoroughly
- Do NOT add information not present in the context
- Do NOT use bullet points or lists

CONTEXT:
{context}

COMPREHENSIVE SUMMARY:"""
)

def enhanced_rag_summary(vstore, k: int = 8):
    retriever = vstore.as_retriever(search_kwargs={"k": k})
    
    try:
        docs = retriever.get_relevant_documents("")
    except Exception:
        docs = retriever.invoke("Give me the most important content from this document.")
    
    docs_sorted = sorted(docs, key=lambda d: d.metadata.get("page", 0))
    context = "\n\n".join(d.page_content for d in docs_sorted)
    
    filled = IMPROVED_RAG_PROMPT.format(context=context)
    summary = llm.invoke(filled).strip()
    
    if len(summary.split()) < 50:
        logging.info("Summary too short, attempting expansion...")
        expansion_prompt = f"""The following summary is incomplete. Expand it with more details from the CONTEXT while preserving all numbers and facts exactly.

Current summary: {summary}

CONTEXT:
{context}

EXPANDED SUMMARY (8-12 sentences):"""
        summary = llm.invoke(expansion_prompt).strip()
    
    return summary, docs_sorted

# --------------------------- SELF-CHECK ---------------------------
def semantic_score(summary: str, src_docs, model):
    s_emb = model.encode(summary, convert_to_tensor=True)
    d_emb = model.encode([d.page_content for d in src_docs], convert_to_tensor=True)
    scores = util.cos_sim(s_emb, d_emb)[0]
    return float(scores.mean().item())

# --------------------------- GEMINI-BASED CLAIM EXTRACTION ---------------------------
def extract_claims_with_gemini(text: str, delay: float = 2.0) -> List[str]:
    """
    Use Gemini to intelligently extract complete, verifiable factual claims from text.
    Returns a list of complete claim strings.
    """
    import time
    
    if not gemini_client:
        logging.warning("Gemini client not available for claim extraction")
        return []
    
    prompt = f"""You are an expert fact extractor. Extract ALL verifiable factual claims from the text below.

IMPORTANT INSTRUCTIONS:
1. Extract COMPLETE claims as full sentences (not fragments)
2. Each claim should be a standalone factual statement
3. Include claims about: numbers, dates, measurements, statistics, exchange rates, historical facts, geographical data, scientific facts
4. Preserve exact numbers and units as written
5. Return ONLY a JSON array of claim strings, nothing else
6. Each claim should be independently verifiable

Example output format:
["The population of India was approximately 1.428 billion in 2023.", "Mount Everest has an official height of 8,848.86 meters."]

TEXT TO ANALYZE:
{text[:3000]}

JSON OUTPUT (array of claim strings only):"""

    try:
        resp = gemini_client.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,
                top_p=0.95,
                max_output_tokens=2000,
            )
        )
        
        if not resp.candidates or not resp.candidates[0].content.parts:
            logging.warning("Empty response from Gemini for claim extraction")
            return []
        
        response_text = resp.candidates[0].content.parts[0].text.strip()
        
        # Clean the response - remove markdown code blocks if present
        response_text = re.sub(r'^```json\s*', '', response_text)
        response_text = re.sub(r'^```\s*', '', response_text)
        response_text = re.sub(r'\s*```$', '', response_text)
        response_text = response_text.strip()
        
        # Parse JSON
        claims = json.loads(response_text)
        
        if isinstance(claims, list):
            # Filter out empty or very short claims
            valid_claims = [c.strip() for c in claims if isinstance(c, str) and len(c.strip()) > 20]
            logging.info(f"Gemini extracted {len(valid_claims)} claims")
            return valid_claims
        else:
            logging.warning(f"Unexpected response format from Gemini: {type(claims)}")
            return []
            
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse Gemini response as JSON: {e}")
        logging.error(f"Response was: {response_text[:500]}")
        return []
    except Exception as e:
        logging.error(f"Error in Gemini claim extraction: {e}")
        return []
    
    finally:
        time.sleep(delay)

# --------------------------- GEMINI VERIFICATION ---------------------------
def gemini_verify_claim(claim: str, context: str = "") -> Dict:
    if not gemini_client:
        return {"verdict": "SKIP", "evidence": "No Gemini API configured.", "updated_claim": None, "source": None}
    
    prompt = f"""You are a rigorous fact-checker. Verify the following claim using your knowledge and reasoning.

CLAIM TO VERIFY: "{claim}"

INSTRUCTIONS:
1. Determine the verdict:
   - CORRECT: Claim matches reliable information
   - UPDATED: Claim is outdated; provide the current correct information
   - CONTRADICTED: Claim is demonstrably false; explain why
   - UNVERIFIABLE: Cannot verify with available information
   
2. Respond in EXACTLY this format (one line):
   CORRECT
   OR
   UPDATED | updated_claim: [corrected information] | evidence: [brief explanation]
   OR
   CONTRADICTED | evidence: [why it's false]
   OR
   UNVERIFIABLE

Do not add any other text. Be precise and fact-based.
"""
    
    try:
        if use_grounding:
            try:
                resp = gemini_client.generate_content(
                    prompt,
                    tools='google_search_retrieval',
                    generation_config=genai.GenerationConfig(
                        temperature=0.1,
                        top_p=0.95,
                        max_output_tokens=500,
                    )
                )
            except:
                resp = gemini_client.generate_content(
                    prompt,
                    generation_config=genai.GenerationConfig(
                        temperature=0.1,
                        top_p=0.95,
                        max_output_tokens=500,
                    )
                )
        else:
            resp = gemini_client.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    top_p=0.95,
                    max_output_tokens=500,
                )
            )
        
        if not resp.candidates or not resp.candidates[0].content.parts:
            logging.warning(f"Empty response from Gemini for claim: {claim[:50]}")
            return {"verdict": "ERROR", "evidence": "Empty response from API", "updated_claim": None, "source": None}
        
        text = resp.candidates[0].content.parts[0].text.strip()
        
    except Exception as e:
        error_msg = str(e)
        logging.error(f"Gemini error for claim '{claim[:50]}...': {error_msg}")
        
        if "api key" in error_msg.lower() or "leaked" in error_msg.lower():
            return {"verdict": "ERROR", "evidence": "API key invalid or leaked. Please generate a new key.", "updated_claim": None, "source": None}
        elif "quota" in error_msg.lower() or "rate" in error_msg.lower():
            return {"verdict": "ERROR", "evidence": "API rate limit exceeded. Please try again later.", "updated_claim": None, "source": None}
        else:
            return {"verdict": "ERROR", "evidence": f"API error: {error_msg[:100]}", "updated_claim": None, "source": None}
    
    # Parse response
    first_line = text.splitlines()[0].strip()
    
    if first_line.startswith("CORRECT"):
        return {"verdict": "CORRECT", "evidence": None, "updated_claim": None, "source": None, "raw": first_line}
    
    if first_line.startswith("UNVERIFIABLE"):
        return {"verdict": "UNVERIFIABLE", "evidence": None, "updated_claim": None, "source": None, "raw": first_line}
    
    parts = [p.strip() for p in first_line.split("|")]
    tag = parts[0]
    out = {"verdict": tag, "evidence": None, "updated_claim": None, "source": None, "raw": first_line}
    
    for p in parts[1:]:
        if ":" in p:
            key, val = p.split(":", 1)
            key = key.strip().lower()
            val = val.strip()
            if key == "updated_claim":
                out["updated_claim"] = val
            elif key == "evidence":
                out["evidence"] = val
            elif key == "source":
                out["source"] = val
    
    return out

def verify_claims_with_gemini(claims: List[str], delay: float = 4.5) -> List[Tuple[str, Dict]]:
    """
    Verify a list of claims using Gemini API.
    
    Parameters:
    - claims: List of claim strings to verify
    - delay: Seconds to wait between API calls
    
    Returns:
    - List of tuples (claim, verdict_dict)
    """
    import time
    
    results = []
    errors_count = 0
    max_errors = 5
    
    for idx, claim in enumerate(claims):
        if errors_count >= max_errors:
            logging.warning(f"Stopping verification after {max_errors} consecutive errors")
            for remaining_claim in claims[idx:]:
                results.append((remaining_claim, {"verdict": "SKIPPED", "evidence": "Stopped due to repeated API errors"}))
            break
        
        verdict = gemini_verify_claim(claim)
        
        # Handle rate-limit errors
        if verdict.get("verdict") == "ERROR" and "quota" in (verdict.get("evidence") or "").lower():
            logging.warning(f"Rate limit hit. Waiting {delay}s before retry...")
            time.sleep(delay)
            verdict = gemini_verify_claim(claim)
        
        if verdict.get("verdict") == "ERROR":
            errors_count += 1
        else:
            errors_count = 0
        
        results.append((claim, verdict))
        time.sleep(delay)
    
    return results

# --------------------------- VERIFIED SUMMARY GENERATION ---------------------------
def generate_verified_summary(original_summary: str, verification_results: List[Tuple[str, Dict]]) -> str:
    """
    Generate a final verified summary by incorporating verification results.
    Replaces contradicted/updated claims with corrections.
    """
    if not gemini_client:
        return original_summary
    
    # Compile correction information
    corrections = []
    for claim, verdict in verification_results:
        if verdict.get("verdict") == "UPDATED" and verdict.get("updated_claim"):
            corrections.append(f"- Update: {claim} → {verdict.get('updated_claim')}")
        elif verdict.get("verdict") == "CONTRADICTED" and verdict.get("evidence"):
            corrections.append(f"- Incorrect: {claim} (Reason: {verdict.get('evidence')})")
    
    if not corrections:
        return original_summary  # No corrections needed
    
    correction_text = "\n".join(corrections)
    
    prompt = f"""You are an expert editor. Revise the ORIGINAL SUMMARY below by applying the CORRECTIONS provided.

ORIGINAL SUMMARY:
{original_summary}

CORRECTIONS TO APPLY:
{correction_text}

INSTRUCTIONS:
1. Maintain the overall structure and flow of the original summary
2. Replace or remove contradicted claims
3. Update outdated information with current data
4. Keep all correct information unchanged
5. Ensure the revised summary is coherent and well-written
6. Do NOT add new information beyond the corrections provided

REVISED SUMMARY:"""
    
    try:
        resp = gemini_client.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.2,
                top_p=0.95,
                max_output_tokens=1000,
            )
        )
        
        if resp.candidates and resp.candidates[0].content.parts:
            verified_summary = resp.candidates[0].content.parts[0].text.strip()
            return verified_summary
        else:
            return original_summary
            
    except Exception as e:
        logging.error(f"Error generating verified summary: {e}")
        return original_summary

# --------------------------- PDF DISPLAY ---------------------------
@st.cache_data
def pdf_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def show_pdf(path: str):
    b64 = pdf_base64(path)
    st.markdown(
        f'<iframe src="data:application/pdf;base64,{b64}" width="100%" height="800" type="application/pdf"></iframe>',
        unsafe_allow_html=True,
    )

# --------------------------- UI ---------------------------
def main():
    st.title("🔍 Live Fact-Checked PDF Summarizer — Gemini Edition")
    st.markdown("""
    **Upload a PDF → Generate comprehensive summary → AI extracts complete claims → Verify each claim via Gemini**
    
    Enhanced features:
    - ✅ **Gemini-powered claim extraction** - extracts complete, meaningful claims (not fragments)
    - ✅ Better summary generation with more context
    - ✅ Live fact-checking with reliable sources
    - ✅ Smart verification with detailed results
    - ✅ **NEW: Verified summary generation** - automatically corrects errors
    """)
    
    # API Key status
    if not gemini_client:
        st.error("""
        ⚠️ **Gemini API Not Configured**
        
        To enable live fact-checking:
        1. Get a free API key from [Google AI Studio](https://makersuite.google.com/app/apikey)
        2. Create a `.env` file in your project directory
        3. Add this line: `GEMINI_API_KEY=your-key-here`
        4. Restart the application
        
        **Note**: If you see "API key leaked" error, your key was exposed and blocked. Generate a new one.
        """)
    else:
        if use_grounding:
            st.success("✅ Gemini API configured with Google Search grounding for real-time fact-checking")
        else:
            st.info("ℹ️ Gemini API configured (using model knowledge only - grounding not available on this API key)")
    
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
        st.info("📄 Uploaded PDF")
        show_pdf(fpath)
    
    with col_res:
        st.info("📊 Summary & Live Verification")
        
        with st.spinner("Building/retrieving vectorstore…"):
            vstore = build_vectorstore(fpath, file_hash)
        
        with st.spinner("Generating enhanced RAG summary…"):
            summary, src_chunks = enhanced_rag_summary(vstore, k=8)
        
        st.success("✅ Summary ready")
        st.markdown("### Original Summary")
        st.markdown(summary)
        
        score = semantic_score(summary, src_chunks, sent_model)
        st.metric("Semantic Alignment Score", f"{score:.4f}")
        
        # Extract claims using Gemini
        if gemini_client:
            st.markdown("---")
            st.subheader("🤖 AI-Powered Claim Extraction & Verification")
            
            with st.spinner("🔍 Using Gemini to extract complete factual claims..."):
                full_text = "\n\n".join(d.page_content for d in src_chunks)
                extracted_claims = extract_claims_with_gemini(full_text, delay=2.0)
            
            if extracted_claims:
                st.success(f"✅ Extracted {len(extracted_claims)} complete claims")
                
                with st.expander("📋 View extracted claims"):
                    for i, claim in enumerate(extracted_claims, 1):
                        st.markdown(f"**{i}.** {claim}")
                
                if st.button("🚀 Verify All Claims with Gemini", type="primary"):
                    with st.spinner(f"Verifying {len(extracted_claims)} claims..."):
                        verification_results = verify_claims_with_gemini(extracted_claims, delay=4.5)
                    
                    st.subheader("📊 Verification Results")
                    
                    # Categorize results
                    correct = [r for r in verification_results if r[1].get("verdict") == "CORRECT"]
                    updated_claims = [r for r in verification_results if r[1].get("verdict") == "UPDATED"]
                    contradicted = [r for r in verification_results if r[1].get("verdict") == "CONTRADICTED"]
                    unverifiable = [r for r in verification_results if r[1].get("verdict") == "UNVERIFIABLE"]
                    errors = [r for r in verification_results if r[1].get("verdict") == "ERROR"]
                    skipped = [r for r in verification_results if r[1].get("verdict") == "SKIPPED"]
                    
                    # Metrics
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("✅ Correct", len(correct))
                    col2.metric("🔄 Updated", len(updated_claims))
                    col3.metric("❌ Contradicted", len(contradicted))
                    col4.metric("❓ Unverifiable", len(unverifiable))
                    
                    # Generate verified summary if there are corrections
                    if updated_claims or contradicted:
                        st.markdown("---")
                        st.markdown("### 🎯 Final Verified Summary")
                        with st.spinner("📝 Generating verified summary with corrections..."):
                            verified_summary = generate_verified_summary(summary, verification_results)
                        
                        st.success("✅ Verified Summary Generated")
                        st.markdown(verified_summary)
                        
                        # Show what changed
                        with st.expander("🔍 View Changes Made"):
                            st.markdown("**Original Summary:**")
                            st.info(summary)
                            st.markdown("**Verified Summary:**")
                            st.success(verified_summary)
                        
                        # Store verified summary
                        st.session_state.verified_summary = verified_summary
                    else:
                        st.success("✅ No corrections needed - original summary is fully verified!")
                        st.session_state.verified_summary = summary
                    
                    st.markdown("---")
                    
                    # Show errors
                    if errors:
                        st.error(f"⚠️ {len(errors)} claims encountered API errors. Check your API key and quota.")
                        with st.expander("Show API errors"):
                            for claim, v in errors[:10]:
                                st.code(f"{claim}: {v.get('evidence', 'Unknown error')}")
                    
                    if skipped:
                        st.warning(f"⏭️ {len(skipped)} claims were skipped due to repeated API errors.")
                    
                    # Show updated claims
                    if updated_claims:
                        st.markdown("### 🔄 Updated Claims")
                        for claim, v in updated_claims:
                            st.warning(f"**Original:** {claim}  \n**Updated to:** {v.get('updated_claim')}  \n**Evidence:** {v.get('evidence')}")
                    
                    # Show contradicted claims
                    if contradicted:
                        st.markdown("### ❌ Contradicted Claims")
                        for claim, v in contradicted:
                            st.error(f"**Claim:** {claim}  \n**Why false:** {v.get('evidence')}")
                    
                    # Show correct claims
                    with st.expander(f"✅ Correct claims ({len(correct)})"):
                        for claim, v in correct:
                            st.success(f"✓ {claim}")
                    
                    # Show unverifiable claims
                    with st.expander(f"❓ Unverifiable claims ({len(unverifiable)})"):
                        for claim, v in unverifiable:
                            st.info(f"? {claim}")
                    
                    # Store in session state
                    st.session_state.verification_results = verification_results
                    st.session_state.extracted_claims = extracted_claims
            else:
                st.warning("⚠️ No claims could be extracted from the document")
        else:
            st.warning("⚠️ Gemini API not configured — claim extraction and verification unavailable")
        
        with st.expander("📚 Source Chunks Used"):
            for i, d in enumerate(src_chunks, 1):
                page = d.metadata.get("page", "?")
                st.markdown(f"**Chunk {i}** (Page {page})")
                st.code(d.page_content[:800] + ("..." if len(d.page_content) > 800 else ""), language="text")

if __name__ == "__main__":
    if "verification_results" not in st.session_state:
        st.session_state.verification_results = None
    if "extracted_claims" not in st.session_state:
        st.session_state.extracted_claims = None
    if "verified_summary" not in st.session_state:
        st.session_state.verified_summary = None
    
    main()
