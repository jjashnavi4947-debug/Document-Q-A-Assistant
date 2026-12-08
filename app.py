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
st.write("Upload any PDF/TXT or use the built-in BookNook document—ask via Type or Voice-to-Text.")

if "reset_id" not in st.session_state:
    st.session_state.reset_id = 0

def do_reset():
    st.session_state.reset_id += 1

DEFAULT_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books.

Standard shipping takes 3 to 5 business days and is free on orders over $30. Orders under $30 have a flat shipping fee of $4.99. International shipping takes 7 to 14 business days.

We accept returns within 30 days of delivery in original condition. Refunds appear within 5 to 7 business days. Digital e-book purchases are non-refundable.

BookNook Plus costs $39 per year and gives free shipping on all orders, early access to pre-orders, and a 10% discount on all print books.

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

def get_models(client):
    return [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen"])
    ]

def fix_voice_query(api_key, raw_q):
    client = get_client(api_key)
    prompt = (
        "Clean up this query: if the speaker corrected themselves mid-sentence, keep ONLY the final corrected question. "
        "Fix misheard AI/Python terms (rock/rack/rag/mick -> RAG, yellamma/elm/llm -> LLM, num pie -> NumPy). "
        "Return ONLY the clean question, nothing else."
    )
    for m in get_models(client):
        try:
            res = client.chat.completions.create(
                model=m,
                temperature=0.0,
                max_tokens=50,
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": raw_q}]
            )
            fixed = (res.choices[0].message.content or "").strip()
            if fixed:
                return fixed
        except Exception:
            continue
    return raw_q

def ask_llm(api_key, question, context):
    client = get_client(api_key)
    sys_msg = (
        "Output ONLY the bare, direct answer from Context with ZERO extra or introductory words. "
        "If Context has code for the question: output ONLY the exact ```python ``` code block. "
        "If Context has NO code: output ONLY ONE crisp direct sentence. "
        "If Context does NOT directly answer the specific question, output ONLY: I don't know, this isn't in the document."
    )
    for m in get_models(client):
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

    input_method = st.radio("Choose Question Mode:", ["⌨️ Type Question", "🎙️ Voice-to-Text"], horizontal=True)

    c1, c2 = st.columns([5, 1.2])
    with c1:
        user_q = st.text_input("Your Question:", key=f"q_input_{st.session_state.reset_id}")
    with c2:
        st.write("")
        st.write("")
        st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

    if input_method == "🎙️ Voice-to-Text":
        components.html("""
        <div style="display:flex; align-items:center; gap:10px; font-family:sans-serif;">
          <button id="sBtn" onclick="oneClickSpeak()" style="background:linear-gradient(135deg,#4F46E5,#2563EB); color:white; border:none; padding:9px 18px; border-radius:8px; font-weight:600; cursor:pointer; font-size:13px;">
            🎙️ Speak Now
          </button>
          <span id="vStat" style="font-size:13px; color:#475569;">Click Speak Now and ask in English</span>
        </div>
        <script>
        let activeRec = null;
        let stopTimer = null;
        function oneClickSpeak() {
          const btn = document.getElementById('sBtn');
          const st = document.getElementById('vStat');
          if (activeRec) { try { activeRec.stop(); } catch(e) {} return; }
          const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
          if (!SR) { st.innerText = 'Use Chrome or Edge'; return; }
          const rec = new SR();
          activeRec = rec;
          rec.lang = 'en-IN';
          rec.continuous = true;
          rec.interimResults = true;
          btn.style.background = '#059669';
          btn.innerText = '🟢 Listening...';
          st.innerText = 'Speak clearly...';
          let finalParts = [];
          let lastInterim = '';
          rec.onresult = (e) => {
            lastInterim = '';
            for (let i = e.resultIndex; i < e.results.length; i++) {
              if (e.results[i].isFinal) finalParts.push(e.results[i][0].transcript.trim());
              else lastInterim += e.results[i][0].transcript;
            }
            st.innerText = '🗣️ ' + (finalParts.join(' ') + ' ' + lastInterim).trim();
            clearTimeout(stopTimer);
            stopTimer = setTimeout(() => { try { rec.stop(); } catch(err) {} }, 1500);
          };
          rec.onend = () => {
            clearTimeout(stopTimer);
            btn.style.background = 'linear-gradient(135deg,#4F46E5,#2563EB)';
            btn.innerText = '🎙️ Speak Now';
            activeRec = null;
            const spoken = (finalParts.join(' ') + ' ' + lastInterim).trim();
            if (spoken) {
              st.innerText = '✅ "' + spoken + '"';
              const inputs = window.parent.document.querySelectorAll('input[type="text"]');
              const qBox = inputs[inputs.length - 1];
              if (qBox) {
                const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
                setter.call(qBox, spoken);
                qBox.dispatchEvent(new Event('input', { bubbles: true }));
                qBox.dispatchEvent(new Event('change', { bubbles: true }));
                qBox.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
              }
            }
          };
          rec.onerror = () => {
            clearTimeout(stopTimer);
            btn.style.background = 'linear-gradient(135deg,#4F46E5,#2563EB)';
            btn.innerText = '🎙️ Speak Now';
            activeRec = null;
          };
          rec.start();
        }
        </script>
        """, height=46)

    if user_q.strip():
        clean_q = fix_voice_query(groq_key, user_q) if (groq_key.strip() and input_method == "🎙️ Voice-to-Text") else user_q
        q_emb = embedder.encode([clean_q], normalize_embeddings=True)[0]
        sem_scores = doc_embs @ q_emb
        q_words = [w for w in re.findall(r'\w+', clean_q.lower()) if len(w) > 1]
        kw_scores = np.array([sum(1 for w in q_words if w in c["text"].lower()) / max(1, len(q_words)) for c in chunks])
        scores = 0.5 * sem_scores + 0.5 * kw_scores
        top_idx = np.argsort(scores)[::-1][:min(top_k, len(chunks))]

        if scores[top_idx[0]] < 0.15:
