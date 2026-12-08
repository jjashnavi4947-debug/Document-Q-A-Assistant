import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import re, io
from groq import Groq

st.set_page_config(page_title="Semantic Document Q&A (RAG)", page_icon="🧠", layout="centered")
st.title("🧠 Semantic Document Q&A Assistant (RAG)")
st.write("Upload any PDF/TXT or use the built-in BookNook document—ask via Type or Voice-to-Text.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

STOP = {"what", "does", "the", "do", "is", "are", "how", "why", "use", "used", "using", "instead", "when", "where", "which", "who", "a", "an", "in", "on", "of", "to", "for", "with", "and", "or", "can", "you", "explain", "tell", "me", "about", "define", "meaning", "only", "difference", "between"}

DEFAULT_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books.
Standard shipping takes 3 to 5 business days and is free on orders over \$30. Orders under \$30 have a flat shipping fee of \$4.99. International shipping takes 7 to 14 business days.
We accept returns within 30 days of delivery in original condition. Refunds appear within 5 to 7 business days. Digital e-book purchases are non-refundable.
BookNook Plus costs \$39 per year and gives free shipping on all orders, early access to pre-orders, and a 10% discount on all print books.
Customer support is available Monday through Saturday, 9:00 AM to 6:00 PM at support@booknook.com or 1-800-555-0199."""

def chunk_text(text, src="BookNook_Policy.txt", size=850, overlap=150):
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
                if b[s:s + size].strip():
                    chunks.append({"source": src, "text": b[s:s + size].strip()})
    return chunks

@st.cache_resource(show_spinner=False)
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource(show_spinner=False)
def learn_doc(blobs):
    chunks = []
    for name, data in blobs:
        txt = data.decode("utf-8", errors="ignore") if not name.lower().endswith(".pdf") else "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        chunks.extend(chunk_text(txt, "BookNook_Policy.txt" if name == "__DEF__" else name))
    return (chunks, load_embedder().encode([c["text"] for c in chunks], normalize_embeddings=True)) if chunks else None

@st.cache_resource(show_spinner=False)
def get_fast_models(key):
    client = Groq(api_key=key.strip())
    ids = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen", "deepseek", "r1"])]
    fast = [m for m in ids if "8b" in m.lower() or "instant" in m.lower()]
    return client, fast + [m for m in ids if m not in fast]

@st.cache_data(show_spinner=False)
def whisper_transcribe(key, audio_bytes, fname):
    client, _ = get_fast_models(key)
    res = client.audio.transcriptions.create(
        file=(fname, audio_bytes),
        model="whisper-large-v3-turbo",
        language="en",
        prompt="Why use NumPy instead of Python lists? What is LLM? What is Groq? What is RAG? Retrieval-Augmented Generation, Large Language Model, LangChain, Python, NumPy, Pandas, SQL, FAISS, Embeddings, LoRA, Transformers.",
        temperature=0.0
    )
    return re.sub(r'\bnumbay\b', 'NumPy', res.text.strip(), flags=re.IGNORECASE)

@st.cache_data(show_spinner=False)
def ask_groq(key, q, ctx):
    client, models = get_fast_models(key)
    sys = (
        "You are a precise Document Q&A assistant. Answer ONLY using facts explicitly present in Context.\n"
        "1. NEVER repeat the question or question number (like Q1, Q2) and NEVER use outside general knowledge.\n"
        "2. If Context has code for the asked question: output ONLY the exact ```python ``` code block.\n"
        "3. If Context explains the concept or comparison (even if phrased differently, e.g. 'NumPy array vs Python list' answers 'why use numpy instead of python lists'): output 1-2 COMPLETE, crisp sentences from Context without cutting off.\n"
        "4. Only if Context has NO mention or explanation of the asked topic at all, output ONLY: I don't know, this isn't in the document."
    )
    for m in models:
        try:
            r = client.chat.completions.create(model=m, temperature=0.0, max_tokens=500, messages=[{"role": "system", "content": sys}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return "I don't know, this isn't in the document."

with st.sidebar:
    st.header("🔑 Groq API Key")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    top_k = st.slider("Top-K Chunks", 5, 25, 12)

mode = st.radio("Document Source:", ["Built-in BookNook Doc", "Upload PDF / TXT"], horizontal=True)
blobs = (("__DEF__", DEFAULT_DOC.encode()),) if mode == "Built-in BookNook Doc" else tuple((f.name, f.getvalue()) for f in (st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True) or []))
learned = learn_doc(blobs) if blobs else None

if learned:
    chunks, embs = learned
    q_mode = st.radio("Choose Question Mode:", ["⌨️ Type Question", "🎙️ Voice-to-Text"], horizontal=True)

    spoken_val = ""
    if q_mode == "🎙️ Voice-to-Text":
        audio = st.audio_input("🎙️ Click mic → wait for 00:01 → speak full question → click stop:", key=f"mic_{st.session_state.reset_id}")
        if audio:
            if not groq_key.strip():
                st.error("Enter Groq API Key in sidebar first!")
            else:
                spoken_val = whisper_transcribe(groq_key, audio.getvalue(), audio.name)

    c1, c2, c3 = st.columns([4.8, 1.3, 1.2])
    with c1:
        user_q = st.text_input("Your Question:", value=spoken_val, key=f"q_{st.session_state.reset_id}_{hash(spoken_val)}")
    with c2:
        st.write(""); st.write("")
        search_btn = st.button("🔍 Search", use_container_width=True)
    with c3:
        st.write(""); st.write("")
        st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

    if (search_btn or user_q.strip()) and user_q.strip():
        qw = [w.rstrip('s') for w in re.findall(r'\w+', user_q.lower()) if len(w) > 1 and w not in STOP]
        if not qw:
            qw = [w for w in re.findall(r'\w+', user_q.lower()) if len(w) > 1]
        kw = np.array([sum(1 for w in qw if re.search(rf'\b{re.escape(w)}s?\b', c["text"].lower())) / max(1, len(qw)) for c in chunks])
        scores = 0.5 * (embs @ load_embedder().encode([user_q], normalize_embeddings=True)[0]) + 0.5 * kw
        top = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
        if not groq_key.strip():
            st.error("Enter Groq API Key in sidebar!")
        else:
            ans = ask_groq(groq_key, user_q, "\n\n".join(chunks[i]["text"] for i in top))
            if "i don't know" in ans.lower():
                st.warning(f"**Answer:** {ans}")
            else:
                st.success(f"**Answer:**\n\n{ans}")
        st.subheader("🔍 Top Matched Sections")
        for r, i in enumerate(top[:4], 1): st.markdown(f"**Rank {r}** — {chunks[i]['source']} (`{scores[i]:.2f}`)"); st.caption(chunks[i]["text"])
