# app.py
import os
import streamlit as st
import fitz  # PyMuPDF
from typing import List
import numpy as np

# -------------------------
# Optional imports (may be heavy)
# -------------------------
try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    SentenceTransformer = None
    st = st if 'st' in globals() else None
    print("sentence-transformers not available:", e)

# IBM watsonx sdk (pip package name: watsonx-ai or ibm-watsonx-ai depending on SDK)
try:
    # Newer SDK name: watsonx-ai (or ibm_watsonx_ai)
    from ibm_watsonx_ai.foundation_models import Model
    from ibm_watsonx_ai import Credentials
except Exception as e:
    Model = None
    Credentials = None
    print("ibm_watsonx_ai SDK not available:", e)

# FAISS
try:
    import faiss
except Exception as e:
    faiss = None
    print("faiss not available:", e)


# -------------------------
# Helpers: PDF extraction
# -------------------------
def extract_text_from_pdf(uploaded_file) -> str:
    """Return full text from a file-like PDF uploaded via Streamlit."""
    # uploaded_file is a stream - we convert to bytes and open
    try:
        file_bytes = uploaded_file.read()
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text("text")
        return text
    except Exception as e:
        print("PDF extraction error:", e)
        return ""


# -------------------------
# Helpers: Chunking
# -------------------------
def chunk_text(text: str, chunk_size: int = 600, overlap: int = 50) -> List[str]:
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


# -------------------------
# Embeddings using SentenceTransformers (Hugging Face)
# -------------------------
EMBED_MODEL_NAME = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

embedding_model = None
def load_embedding_model():
    global embedding_model
    if embedding_model is None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers not installed. Run: pip install sentence-transformers")
        # If you have a Hugging Face token you can set it in env var HUGGINGFACE_TOKEN or HF_TOKEN
        hf_token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")
        if hf_token:
            # If you want the model to download using token (private models), set environment variable
            os.environ["HF_HOME"] = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
            os.environ["HF_DATASETS_OFFLINE"] = "0"
            # Some transformers libs automatically use HUGGINGFACE_TOKEN from env via huggingface_hub
        embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
    return embedding_model

def create_faiss_index_from_chunks(chunks: List[str]):
    if faiss is None:
        raise RuntimeError("faiss not installed. Run: pip install faiss-cpu")
    model = load_embedding_model()
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))
    return index, embeddings

def retrieve_top_k(query: str, chunks: List[str], index, top_k: int=3) -> List[str]:
    model = load_embedding_model()
    q_vec = model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_vec.astype(np.float32), top_k)
    results = []
    for idx in I[0]:
        if idx < 0 or idx >= len(chunks):
            continue
        results.append(chunks[idx])
    return results


# -------------------------
# IBM watsonx Granite inference
# -------------------------
def init_watsonx_model():
    """Initialize and return an ibm watsonx Model object.
       Requires these environment variables:
         - WATSONX_API_KEY
         - WATSONX_URL  (e.g. https://us-south.ml.cloud.ibm.com)
         - WATSONX_MODEL_ID (e.g. watsonx/ibm/granite-13b-instruct-v1)
    """
    api_key = os.getenv("WATSONX_API_KEY")
    url = os.getenv("WATSONX_URL")
    model_id = os.getenv("WATSONX_MODEL_ID")
    if not api_key or not url or not model_id:
        raise RuntimeError("Set WATSONX_API_KEY, WATSONX_URL and WATSONX_MODEL_ID environment variables.")
    if Credentials is None or Model is None:
        raise RuntimeError("ibm_watsonx_ai SDK not installed. Run: pip install ibm-watsonx-ai or watsonx-ai (check package name).")
    creds = Credentials(url=url, api_key=api_key)
    # Create a Model instance (SDK may differ across versions; adapt if needed)
    model = Model(model_id=model_id, credentials=creds)
    return model

def generate_answer_with_watsonx(model, question: str, context: str, max_tokens: int=512):
    """
    Use the watsonx Model instance to generate a completion.
    NOTE: SDKs and call signatures differ by release. This tries a 'generate' or 'generate_text' pattern.
    """
    # Keep prompt small + explicit instruction
    prompt = (
        "You are an assistant that answers questions using ONLY the provided context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\nAnswer concisely and cite the relevant context excerpts.\n"
    )
    # Many IBM examples use model.generate_text or model.generate; adapt based on SDK version
    try:
        # Preferred attempt
        resp = model.generate_text(prompt=prompt, max_new_tokens=max_tokens, temperature=0.2)
        # resp may be a string or object; try to extract text
        if isinstance(resp, str):
            return resp
        if hasattr(resp, "result"):
            return str(resp.result)
        if isinstance(resp, dict):
            # attempt common keys
            return resp.get("text") or str(resp)
        return str(resp)
    except Exception as e:
        print("generate_text failed, trying generic generate...", e)
    try:
        resp = model.generate(prompt=prompt, max_new_tokens=max_tokens, temperature=0.2)
        # Inspect for common fields
        if isinstance(resp, dict):
            return resp.get("output", {}).get("text", str(resp))
        return str(resp)
    except Exception as e:
        raise RuntimeError(f"Failed to call watsonx model: {e}")


# -------------------------
# Streamlit App UI
# -------------------------
st.set_page_config(page_title="StudyMate (Single-file)", layout="wide")
st.title("📘 StudyMate — PDF Q&A (Streamlit + Hugging Face embeddings + IBM Granite)")

st.sidebar.header("Configuration")
st.sidebar.markdown("Set environment variables before running (HF token, IBM watsonx credentials).")

st.write("Upload one or more PDFs, then ask questions. If you see a blank page, check your browser console and the terminal where you ran Streamlit for errors.")

uploaded_files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

col1, col2 = st.columns([3, 1])

with col2:
    st.markdown("**Run-time debug**")
    show_debug = st.checkbox("Show debug messages", value=False)

if uploaded_files:
    # Extract all text and chunk
    full_text = ""
    for f in uploaded_files:
        t = extract_text_from_pdf(f)
        full_text += f"\n\n=== FILE: {getattr(f, 'name', 'uploaded')} ===\n\n"
        full_text += t

    if not full_text.strip():
        st.error("No text could be extracted from the uploaded PDFs. Are they scanned images (OCR needed)?")
    else:
        with st.spinner("Chunking text and building vector index..."):
            chunks = chunk_text(full_text, chunk_size=800, overlap=100)
            if show_debug:
                st.write(f"Total chunks: {len(chunks)}")

            try:
                index, embeddings = create_faiss_index_from_chunks(chunks)
            except Exception as e:
                st.error(f"Failed to build FAISS index: {e}")
                st.stop()

        query = st.text_area("Ask a question about your uploaded PDFs", height=80)
        top_k = st.number_input("Top-k retrieved chunks", min_value=1, max_value=10, value=3)

        if st.button("Get Answer"):
            if not query.strip():
                st.warning("Please type a question.")
            else:
                with st.spinner("Retrieving relevant chunks..."):
                    try:
                        retrieved = retrieve_top_k(query, chunks, index, top_k=top_k)
                    except Exception as e:
                        st.error(f"Retrieval failed: {e}")
                        st.stop()

                context = "\n\n---\n\n".join(retrieved)
                if show_debug:
                    st.write("Retrieved chunk previews:")
                    for i, r in enumerate(retrieved):
                        st.write(f"--- chunk {i} ---")
                        st.write(r[:1000] + ("..." if len(r) > 1000 else ""))

                # Call Watsonx Granite
                try:
                    model = init_watsonx_model()
                except Exception as e:
                    st.error(f"Could not initialize Watsonx model: {e}")
                    st.stop()

                with st.spinner("Generating answer with IBM Granite..."):
                    try:
                        answer = generate_answer_with_watsonx(model, query, context)
                    except Exception as e:
                        st.error(f"LLM generation failed: {e}")
                        st.stop()

                st.subheader("Answer")
                st.write(answer)

                with st.expander("Context (retrieved chunks)"):
                    for i, r in enumerate(retrieved):
                        st.markdown(f"**Chunk {i+1}** (preview):")
                        st.write(r[:1000] + ("..." if len(r) > 1000 else ""))

else:
    st.info("Upload PDFs to begin. If your PDFs are images (scans), you will need OCR before extracting text.")

# Footer tips
st.markdown("---")
st.markdown("**Tips:** If you get a blank page in browser: 1) Run Streamlit with `python -m streamlit run app.py` and watch the terminal for errors. 2) Confirm all required packages are installed and environment variables set. 3) If your PDFs are scanned images, use OCR (Tesseract) first.")
