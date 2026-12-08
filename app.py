import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import re
import io
from groq import Groq

st.set_page_config(page_title="Semantic Document Q&A (RAG)", page_icon="🧠", layout="centered")
st.title("🧠 Semantic Document Q&A Assistant (RAG)")
st.write("Upload any PDF/TXT or use the built-in BookNook document and ask any question.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

DEFAULT_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books.

Standard shipping takes 3 to 5 business days and is free on orders over \$30. Orders under \$30 have a flat shipping fee of \$4.99. International shipping takes 7 to 14 business days.

We accept returns within 30 days of delivery in original condition. Refunds appear within 5 to 7 business days. Digital e-book purchases are non-refundable.

BookNook Plus costs \$39 per year and gives free shipping on all orders, early access to pre-orders, and a 10% discount on all print books.

Customer support is available Monday through Saturday, 9:00 AM to 6:00 PM at support@booknook.com or 1-800-555-0199."""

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
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource(show_spinner=False)
def learn_document(file_blobs):
    chunks = []
    for name, data in file_blobs:
        if name == "__DEFAULT__":
            txt = data.decode("utf-8")
            src = "BookNook_Policy.txt"
        elif name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data))
            txt = "\n\n".join(p.extract_text() or "" for p in reader.pages)
            src = name
        else:
            txt = data.decode("utf-8", errors="ignore")
            src = name
        chunks.extend(chunk_text(txt, src))
    if not chunks:
        return None
    model = load_embedder()
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, embeddings

@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return Groq(api_key=api_key.strip())

def ask_llm(api_key, question, context):
    client = get_client(api_key)
    sys_msg = (
        "Output ONLY the bare, direct answer from the Context with ZERO extra or introductory words.\n"
        "RULES:\n"
        "1. NEVER write filler phrases like 'Based on the context', 'According to the document', 'Here is', or 'The answer is'.\n"
        "2. If Context has code for the asked question: output ONLY the exact ```python ``` code block (no extra text).\n"
        "3. If Context has NO code: output ONLY ONE crisp, direct sentence.\n"
        "4. If the Context does NOT directly answer the specific question asked, output ONLY: I don't know, this isn't in the document."
    )
    avail = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen"])
    ]
    for m in avail:
        try:
            res = client.chat.completions.create(
                model=m,
                temperature=0.0,
                max_tokens=200,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
            )
            txt = (res.choices[0].message.content or "").strip()
            if txt:
                return txt
        except Exception:
            continue
    return "I don't know, this isn't in the document."

with st.sidebar:
    st.header("🔑 Groq API Key")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    top_k = st.slider("Context Depth (Top-K Chunks)", 3, 10, 6)

mode = st.radio("Document Source:", ["Built-in BookNook Doc", "Upload PDF / TXT"], horizontal=True)
blobs = (("__DEFAULT__", DEFAULT_DOC.encode("utf-8")),) if mode == "Built-in BookNook Doc" else ()
if mode == "Upload PDF / TXT":
    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if files:
        blobs = tuple((f.name, f.getvalue()) for f in files)

learned = learn_document(blobs) if blobs else None

if learned:
    chunks, doc_embs = learned
    embedder = load_embedder()

    c1, c2 = st.columns([5, 1])
    with c1:
        user_q = st.text_input("Ask a question:", key=f"q_input_{st.session_state.reset_id}")
    with c2:
        st.write("")
        st.write("")
        st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

    if user_q.strip():
        q_emb = embedder.encode([user_q], normalize_embeddings=True)[0]
        sem_scores = doc_embs @ q_emb
        q_words = [w for w in re.findall(r'\w+', user_q.lower()) if len(w) > 1]
        kw_scores = np.array([
            sum(1 for w in q_words if w in c["text"].lower()) / max(1, len(q_words))
            for c in chunks
        ])
        scores = 0.5 * sem_scores + 0.5 * kw_scores
        top_idx = np.argsort(scores)[::-1][:min(top_k, len(chunks))]

        if scores[top_idx[0]] < 0.15:
            st.warning("**Answer:** I don't know, this isn't in the document.")
        elif not groq_key.strip():
            st.error("Enter Groq API Key in sidebar!")
        else:
            ctx = "\n\n".join(chunks[i]["text"] for i in top_idx)
            ans = ask_llm(groq_key, user_q, ctx)
            if "i don't know" in ans.lower():
                st.warning(f"**Answer:** {ans}")
            else:
                st.success(f"**Answer:**\n\n{ans}")

        st.subheader("🔍 Top Matched Sections")
        for r, i in enumerate(top_idx[:4], 1):
            st.markdown(f"**Rank {r}** — {chunks[i]['source']} (Match Score: `{scores[i]:.2f}`)")
            st.caption(chunks[i]["text"])
