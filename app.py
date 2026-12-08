import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import re
import io
from groq import Groq

st.set_page_config(page_title="Semantic Document Q&A (RAG)", page_icon="🧠", layout="centered")
st.title("🧠 Semantic Document Q&A Assistant (RAG)")
st.write("First learns your entire document, then answers any related question—by voice or text.")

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

@st.cache_resource(show_spinner="🧠 Reading & learning your entire document...")
def learn_document(file_blobs):
    chunks = []
    total_pages = 0
    for name, data in file_blobs:
        if name == "__DEFAULT__":
            txt = data.decode("utf-8")
            src = "BookNook_Policy.txt"
            total_pages += 1
        elif name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data))
            total_pages += len(reader.pages)
            txt = "\n\n".join(p.extract_text() or "" for p in reader.pages)
            src = name
        else:
            txt = data.decode("utf-8", errors="ignore")
            src = name
            total_pages += 1
        chunks.extend(chunk_text(txt, src))
    if not chunks:
        return None
    model = load_embedder()
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, embeddings, total_pages

@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return Groq(api_key=api_key.strip())

def ask_llm(api_key, question, context):
    client = get_client(api_key)
    sys_msg = (
        "You are a strict, accurate document Q&A assistant. Answer ONLY the specific question asked using ONLY the facts and code explicitly stated in the Context.\n"
        "STRICT RULES:\n"
        "1. Do NOT substitute a different topic (for example, if the user asks 'What is LLM?' and the Context only defines 'LangChain' or 'lost-in-the-middle', do NOT give the LangChain definition).\n"
        "2. If Context directly answers the asked question and has code: give 1 short sentence + ONLY the exact ```python ``` code block.\n"
        "3. If Context directly answers the asked question and has NO code: give ONLY the exact direct answer in 1-2 short sentences.\n"
        "4. If the Context does NOT directly define or answer the specific question asked, reply ONLY with exact text: I don't know, this isn't in the document."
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
                max_tokens=320,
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
    chunks, doc_embs, total_pages = learned
    embedder = load_embedder()
    st.info(f"✅ **Document Learned & Ready!** ({total_pages} page(s), {len(chunks)} knowledge sections indexed)")

    c1, c2, c3 = st.columns([5, 1.3, 1.2])
    with c1:
        user_q = st.text_input("Ask anything from the learned document:", key=f"q_input_{st.session_state.reset_id}")
    with c2:
        st.write("")
        st.write("")
        components.html("""
        <button id="sBtn" onclick="oneClickSpeak()" style="width:100%; background:linear-gradient(135deg,#4F46E5,#2563EB); color:white; border:none; padding:9px 8px; border-radius:8px; font-weight:600; cursor:pointer; font-size:13px;">
          🎙️ Speak
        </button>
        <script>
        let activeRec = null;
        function setVal(el, val) {
          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
          setter.call(el, val);
          el.dispatchEvent(new Event('input', { bubbles: true }));
          el.dispatchEvent(new Event('change', { bubbles: true }));
          el.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
        }
        function oneClickSpeak() {
          const btn = document.getElementById('sBtn');
          if (activeRec) { try { activeRec.abort(); } catch(e) {} activeRec = null; }
          const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
          if (!SR) { alert('Use Chrome or Edge'); return; }
          const rec = new SR();
          activeRec = rec;
          rec.lang = 'en-US';
          rec.interimResults = false;
          btn.style.background = '#059669';
          btn.innerText = '🟢 Listening';
          let heard = '';
          rec.onresult = (e) => { heard = e.results[0][0].transcript; };
          rec.onend = () => {
            btn.style.background = 'linear-gradient(135deg,#4F46E5,#2563EB)';
            btn.innerText = '🎙️ Speak';
            activeRec = null;
            if (heard.trim()) {
              const inputs = window.parent.document.querySelectorAll('input[type="text"]');
              const qBox = inputs[inputs.length - 1];
              if (qBox) { qBox.focus(); setVal(qBox, heard.trim()); }
            }
          };
          rec.onerror = () => {
            btn.style.background = 'linear-gradient(135deg,#4F46E5,#2563EB)';
            btn.innerText = '🎙️ Speak';
            activeRec = null;
          };
          rec.start();
        }
        </script>
        """, height=42)
    with c3:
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

        st.subheader("🔍 Top Matched Sections from Learned Document")
        for r, i in enumerate(top_idx[:4], 1):
            st.markdown(f"**Rank {r}** — {chunks[i]['source']} (Match Score: `{scores[i]:.2f}`)")
            st.caption(chunks[i]["text"])
