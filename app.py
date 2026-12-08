import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.pipeline import FeatureUnion
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
import io
from groq import Groq

st.set_page_config(page_title="Voice & Text Document Q&A (RAG)", page_icon="🎙️", layout="centered")
st.title("🎙️ Voice & Text Document Q&A Assistant (RAG)")
st.write("Upload any PDF/TXT or use the built-in BookNook document—type OR speak your question.")

if "mic_key" not in st.session_state:
    st.session_state.mic_key = 0

def reset_mic():
    st.session_state.mic_key += 1

DEFAULT_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books.

Standard shipping takes 3 to 5 business days and is free on orders over \$30. Orders under \$30 have a flat shipping fee of \$4.99. International shipping takes 7 to 14 business days.

We accept returns within 30 days of delivery in original condition. Refunds appear within 5 to 7 business days. Digital e-book purchases are non-refundable.

BookNook Plus costs \$39 per year and gives free shipping on all orders, early access to pre-orders, and a 10% discount on all print books.

Customer support is available Monday through Saturday, 9:00 AM to 6:00 PM at support@booknook.com or 1-800-555-0199."""

NOISE = [
    "what", "are", "the", "a", "an", "of", "to", "in", "for", "on", "with",
    "how", "would", "you", "do", "does", "did", "can", "could", "should",
    "between", "and", "or", "it", "its", "this", "that", "from", "by", "at",
    "as", "be", "been", "have", "has", "give", "explain", "tell", "me", "meaning"
]

def chunk_text(text, src="BookNook_Policy.txt", size=900, overlap=150):
    blocks = re.split(r'(?=\nQ\d+\.|\nTask \d+:)', text.strip())
    chunks = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if len(b) <= size:
            chunks.append({"source": src, "text": b})
        else:
            for s in range(0, len(b), size - overlap):
                piece = b[s:s + size].strip()
                if piece:
                    chunks.append({"source": src, "text": piece})
    return chunks

@st.cache_resource(show_spinner=False)
def build_index(file_blobs):
    chunks = []
    for name, data in file_blobs:
        if name == "__DEFAULT__":
            txt = data.decode("utf-8")
            src = "BookNook_Policy.txt"
        elif name.lower().endswith(".pdf"):
            txt = "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
            src = name
        else:
            txt = data.decode("utf-8", errors="ignore")
            src = name
        chunks.extend(chunk_text(txt, src))
    if not chunks:
        return None
    vec = FeatureUnion([
        ("w", TfidfVectorizer(stop_words=NOISE, token_pattern=r"[a-zA-Z0-9_]+|==|!=|<=|>=", ngram_range=(1, 2), sublinear_tf=True)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))
    ])
    mat = vec.fit_transform([c["text"] for c in chunks])
    use_sem = mat.shape[0] > 15 and mat.shape[1] > 50
    svd, doc_sem = None, None
    if use_sem:
        svd = TruncatedSVD(n_components=min(60, mat.shape[0] - 1, mat.shape[1] - 1), random_state=42)
        doc_sem = normalize(svd.fit_transform(mat))
    return chunks, vec, mat, use_sem, svd, doc_sem

@st.cache_resource(show_spinner=False)
def get_groq_client(api_key):
    return Groq(api_key=api_key.strip())

@st.cache_data(show_spinner=False)
def transcribe_voice(api_key, audio_bytes, audio_name):
    client = get_groq_client(api_key)
    res = client.audio.transcriptions.create(
        file=(audio_name, audio_bytes),
        model="whisper-large-v3-turbo",
        language="en",
        prompt="AI Engineering, RAG, Retrieval-Augmented Generation, LLM, Python, NumPy, Pandas, SQL, FAISS, Embeddings, Vectorization, LoRA, Transformers, MobileNetV2.",
        temperature=0.0
    )
    return res.text.strip()

def ask_llm(api_key, question, context):
    client = get_groq_client(api_key)
    sys_msg = (
        "You are a fast, exact document Q&A assistant. Understand user intent even with typos. "
        "Answer ONLY from Context. If Context has code for the question, give 1 short sentence + ONLY the exact ```python ``` code block. "
        "If Context has no code, give ONLY 1-2 short direct sentences. If unrelated, reply ONLY: I don't know."
    )
    for model_name in ["llama-3.1-8b-instant", "llama3-8b-8192", "gemma2-9b-it"]:
        try:
            res = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                max_tokens=300,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
            )
            return res.choices[0].message.content.strip()
        except Exception:
            continue
    avail = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai"])]
    for model_name in avail:
        try:
            res = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                max_tokens=300,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
            )
            return res.choices[0].message.content.strip()
        except Exception:
            continue
    return "I don't know."

with st.sidebar:
    st.header("🔑 Groq API Key")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    top_k = st.slider("Top-K Chunks", 1, 5, 3)

mode = st.radio("Document Source:", ["Built-in BookNook Doc", "Upload PDF / TXT"], horizontal=True)
blobs = (("__DEFAULT__", DEFAULT_DOC.encode("utf-8")),) if mode == "Built-in BookNook Doc" else ()
if mode == "Upload PDF / TXT":
    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if files:
        blobs = tuple((f.name, f.getvalue()) for f in files)

index_data = build_index(blobs) if blobs else None

if index_data:
    chunks, vec, mat, use_sem, svd, doc_sem = index_data
    ask_mode = st.radio("Ask via:", ["⌨️ Type", "🎙️ Voice"], horizontal=True)
    user_q = ""
    if ask_mode == "⌨️ Type":
        user_q = st.text_input("Enter your question:")
    else:
        col1, col2 = st.columns([4, 1])
        with col1:
            audio = st.audio_input("Click mic & speak:", key=f"mic_{st.session_state.mic_key}")
        with col2:
            st.write("")
            st.write("")
            st.button("🔄 Next Question", on_click=reset_mic)
        if audio and groq_key.strip():
            spoken = transcribe_voice(groq_key, audio.getvalue(), audio.name)
            user_q = st.text_input("🗣️ Transcribed (edit if needed):", value=spoken, key=f"q_{st.session_state.mic_key}")

    if user_q.strip():
        qv = vec.transform([user_q])
        scores = cosine_similarity(qv, mat).flatten()
        if use_sem:
            scores = 0.6 * scores + 0.4 * (doc_sem @ normalize(svd.transform(qv)).T).flatten()
        top_idx = np.argsort(scores)[::-1][:min(top_k, len(chunks))]

        if scores[top_idx[0]] < 0.04:
            st.warning("**Answer:** I don't know.")
        elif not groq_key.strip():
            st.error("Enter Groq API Key in sidebar!")
        else:
            ctx = "\n\n".join(chunks[i]["text"] for i in top_idx)
            ans = ask_llm(groq_key, user_q, ctx)
            st.success(f"**Answer:**\n\n{ans}")

        st.subheader("🔍 Retrieved Source Chunks")
        for r, i in enumerate(top_idx, 1):
            st.markdown(f"**Rank {r}** — {chunks[i]['source']} ({scores[i]:.2f})")
            st.caption(chunks[i]["text"])
