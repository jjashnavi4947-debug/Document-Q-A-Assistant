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
st.write("Understands the real meaning of your question—click Speak or type for instant grounded answers.")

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
def build_semantic_index(file_blobs):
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
    model = load_embedder()
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, embeddings

@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return Groq(api_key=api_key.strip())

def ask_llm(api_key, question, context):
    client = get_client(api_key)
    sys_msg = (
        "You are an intelligent semantic document Q&A assistant. Understand the true meaning and intent of the user's question, "
        "even if they use different words, synonyms, or minor speech-to-text typos.\n"
        "Answer ONLY using the related facts and code in the provided Context.\n"
        "1. If Context has code for the asked concept: give 1 short sentence + ONLY the exact ```python ``` code block.\n"
        "2. If Context has NO code: give ONLY the exact direct answer in 1-2 short sentences.\n"
        "3. Only if the Context has completely unrelated topics and nothing relevant to the question, reply: I don't know."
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
    top_k = st.slider("Top-K Semantic Chunks", 1, 5, 4)

mode = st.radio("Document Source:", ["Built-in BookNook Doc", "Upload PDF / TXT"], horizontal=True)
blobs = (("__DEFAULT__", DEFAULT_DOC.encode("utf-8")),) if mode == "Built-in BookNook Doc" else ()
if mode == "Upload PDF / TXT":
    files = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if files:
        blobs = tuple((f.name, f.getvalue()) for f in files)

index_data = build_semantic_index(blobs) if blobs else None

if index_data:
    chunks, doc_embs = index_data
    embedder = load_embedder()

    components.html("""
    <div style="font-family:sans-serif; display:flex; align-items:center; gap:12px;">
      <button id="micBtn" onclick="startMic()" style="background:linear-gradient(135deg,#4F46E5,#2563EB); color:white; border:none; padding:10px 20px; border-radius:8px; font-weight:600; cursor:pointer; font-size:14px; box-shadow:0 3px 8px rgba(37,99,235,0.3);">
        🎙️ Speak Question
      </button>
      <span id="status" style="font-size:13px; color:#475569;">Click Speak — start talking as soon as button turns GREEN</span>
    </div>
    <script>
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      navigator.mediaDevices.getUserMedia({ audio: true }).then(s => s.getTracks().forEach(t => t.stop())).catch(() => {});
    }
    function startMic() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) { document.getElementById('status').innerText = 'Use Chrome/Edge for instant mic'; return; }
      const rec = new SR();
      rec.lang = 'en-IN';
      rec.interimResults = true;
      rec.maxAlternatives = 1;
      const btn = document.getElementById('micBtn');
      const st = document.getElementById('status');
      btn.style.background = '#D97706';
      btn.innerText = '⏳ Opening Mic...';
      st.innerText = 'Wait 0.2s...';
      let finalTxt = '';
      rec.onaudiostart = () => {
        btn.style.background = 'linear-gradient(135deg,#059669,#10B981)';
        btn.innerText = '🟢 SPEAK NOW!';
        st.innerText = '🎙️ Mic is LIVE — speak from your first word!';
      };
      rec.onresult = (e) => {
        let interim = '';
        for (let i = e.resultIndex; i < e.results.length; i++) {
          if (e.results[i].isFinal) finalTxt += e.results[i][0].transcript;
          else interim += e.results[i][0].transcript;
        }
        st.innerText = '🗣️ ' + (finalTxt || interim);
      };
      rec.onend = () => {
        btn.style.background = 'linear-gradient(135deg,#4F46E5,#2563EB)';
        btn.innerText = '🎙️ Speak Question';
        if (finalTxt.trim()) {
          st.innerText = '✅ Heard: "' + finalTxt.trim() + '"';
          const inputs = window.parent.document.querySelectorAll('input[type="text"]');
          const qBox = inputs[inputs.length - 1];
          if (qBox) {
            const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
            setter.call(qBox, finalTxt.trim());
            qBox.dispatchEvent(new Event('input', { bubbles: true }));
            qBox.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
          }
        } else {
          st.innerText = 'Click Speak — start talking when button turns GREEN';
        }
      };
      rec.onerror = () => {
        btn.style.background = 'linear-gradient(135deg,#4F46E5,#2563EB)';
        btn.innerText = '🎙️ Speak Question';
        st.innerText = 'Click Speak & try again';
      };
      rec.start();
    }
    </script>
    """, height=50)

    c1, c2 = st.columns([5, 1])
    with c1:
        user_q = st.text_input("Enter or speak your question:", key=f"q_input_{st.session_state.reset_id}")
    with c2:
        st.write("")
        st.write("")
        st.button("🔄 Reset", on_click=do_reset)

    if user_q.strip():
        q_emb = embedder.encode([user_q], normalize_embeddings=True)[0]
        scores = doc_embs @ q_emb
        top_idx = np.argsort(scores)[::-1][:min(top_k, len(chunks))]

        if scores[top_idx[0]] < 0.25:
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

        st.subheader("🔍 Top Semantically Retrieved Chunks")
        for r, i in enumerate(top_idx, 1):
            st.markdown(f"**Rank {r}** — {chunks[i]['source']} (Semantic Score: `{scores[i]:.2f}`)")
            st.caption(chunks[i]["text"])
