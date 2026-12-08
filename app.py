import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
import io
from groq import Groq

st.set_page_config(page_title="Document Q&A Assistant (RAG)", page_icon="📚", layout="centered")
st.title("📚 Document Q&A Assistant (RAG)")
st.write("Upload any PDF/TXT or use the built-in BookNook document—type OR speak your question.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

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
    return chunks, vec, mat

@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return Groq(api_key=api_key.strip())

def ask_llm(api_key, question, context):
    client = get_client(api_key)
    sys_msg = (
        "You are a strict document Q&A assistant. Answer ONLY the exact question asked using ONLY the provided Context. "
        "1. If Context has code for the question: give 1 short sentence + ONLY the exact ```python ``` code block. "
        "2. If Context has NO code: give ONLY the exact direct answer in 1-2 short sentences. "
        "3. Only if Context has NO related information at all, reply: I don't know."
    )
    avail = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai"])
    ]
    for m in avail:
        try:
            res = client.chat.completions.create(
                model=m,
                temperature=0.0,
                max_tokens=280,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
            )
            return res.choices[0].message.content.strip()
        except Exception:
            continue
    return "I don't know."

with st.sidebar:
    st.header("🔑 Groq API Key")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    top_k = st.slider("Top-K Chunks", 1, 5, 4)

mode = st.radio("Document Source:", ["Built-in BookNook Doc", "Upload PDF / TXT"], horizontal=True)
blobs = (("__DEFAULT__", DEFAULT_DOC.encode("utf-8")),) if mode == "Built-in BookNook Doc" else ()
if mode == "Upload PDF / TXT":
    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if files:
        blobs = tuple((f.name, f.getvalue()) for f in files)

index_data = build_index(blobs) if blobs else None

if index_data:
    chunks, vec, mat = index_data

    components.html("""
    <div style="font-family:sans-serif; display:flex; align-items:center; gap:10px;">
      <button onclick="startMic()" style="background:linear-gradient(135deg,#4F46E5,#2563EB); color:white; border:none; padding:9px 18px; border-radius:8px; font-weight:600; cursor:pointer; font-size:14px; box-shadow:0 2px 6px rgba(37,99,235,0.3);">
        🎙️ Speak Question
      </button>
      <span id="status" style="font-size:13px; color:#475569;">Click & speak — auto-submits instantly</span>
    </div>
    <script>
    function startMic() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) { document.getElementById('status').innerText = 'Use Chrome/Edge for instant mic'; return; }
      const rec = new SR();
      rec.lang = 'en-IN';
      rec.interimResults = false;
      document.getElementById('status').innerText = '🔵 Listening...';
      rec.onresult = (e) => {
        const text = e.results[0][0].transcript;
        document.getElementById('status').innerText = '✅ Heard: "' + text + '"';
        const inputs = window.parent.document.querySelectorAll('input[type="text"]');
        const qBox = inputs[inputs.length - 1];
        if (qBox) {
          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
          setter.call(qBox, text);
          qBox.dispatchEvent(new Event('input', { bubbles: true }));
          qBox.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
        }
      };
      rec.onerror = () => { document.getElementById('status').innerText = '⚠️ Try speaking again'; };
      rec.start();
    }
    </script>
    """, height=48)

    c1, c2 = st.columns([5, 1])
    with c1:
        user_q = st.text_input("Enter or speak your question:", key=f"q_input_{st.session_state.reset_id}")
    with c2:
        st.write("")
        st.write("")
        st.button("🔄 Reset", on_click=do_reset)

    if user_q.strip():
        qv = vec.transform([user_q])
        scores = cosine_similarity(qv, mat).flatten()
        top_idx = np.argsort(scores)[::-1][:min(top_k, len(chunks))]

        if scores[top_idx[0]] < 0.04:
            st.warning("**Answer:** I don't know.")
        elif not groq_key.strip():
            st.error("Enter Groq API Key in sidebar!")
        else:
            ctx = "\n\n".join(chunks[i]["text"] for i in top_idx)
            ans = ask_llm(groq_key, user_q, ctx)
            if "i don't know" in ans.lower():
                st.warning(f"**Answer:** {ans}")
            else:
                st.success(f"**Answer:**\n\n{ans}")

        st.subheader("🔍 Retrieved Source Chunks")
        for r, i in enumerate(top_idx, 1):
            st.markdown(f"**Rank {r}** — {chunks[i]['source']} ({scores[i]:.2f})")
            st.caption(chunks[i]["text"])
