import streamlit as st
import streamlit.components.v1 as components
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import re, io, base64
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

def get_models(client):
    ids = [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen"])]
    big = [m for m in ids if "70b" in m.lower() or "versatile" in m.lower()]
    return big + [m for m in ids if m not in big]

@st.cache_data(show_spinner=False)
def whisper_from_b64(key, b64_audio):
    client = Groq(api_key=key.strip())
    raw = base64.b64decode(b64_audio)
    res = client.audio.transcriptions.create(
        file=("speech.webm", raw),
        model="whisper-large-v3-turbo",
        language="en",
        prompt="What is LLM? What is Groq? What is RAG? Why use NumPy instead of Python lists? Retrieval-Augmented Generation, Large Language Model, LangChain, Python, NumPy, Pandas, SQL, FAISS, Embeddings, LoRA, Transformers.",
        temperature=0.0
    )
    return res.text.strip()

def ask_groq(key, q, ctx):
    client = Groq(api_key=key.strip())
    sys = (
        "You are a precise Document Q&A assistant. Answer ONLY using facts explicitly present in Context.\n"
        "STRICT RULES:\n"
        "1. NEVER repeat the question or question number (like Q1, Q2) and NEVER use outside general knowledge.\n"
        "2. If Context has code for the asked question: output ONLY the exact ```python ``` code block.\n"
        "3. If Context explains the concept or comparison (even if phrased differently, e.g. 'NumPy array vs Python list' answers 'why use numpy instead of python lists'): output ONLY 1-2 crisp, direct sentences from Context.\n"
        "4. Only if Context has NO mention or explanation of the asked topic at all, output ONLY: I don't know, this isn't in the document."
    )
    for m in get_models(client):
        try:
            r = client.chat.completions.create(model=m, temperature=0.0, max_tokens=220, messages=[{"role": "system", "content": sys}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return "I don't know, this isn't in the document."

with st.sidebar:
    st.header("🔑 Groq API Key")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    top_k = st.slider("Top-K Chunks", 15, 40, 30)

mode = st.radio("Document Source:", ["Built-in BookNook Doc", "Upload PDF / TXT"], horizontal=True)
blobs = (("__DEF__", DEFAULT_DOC.encode()),) if mode == "Built-in BookNook Doc" else tuple((f.name, f.getvalue()) for f in (st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True) or []))
learned = learn_doc(blobs) if blobs else None

if learned:
    chunks, embs = learned
    q_mode = st.radio("Choose Question Mode:", ["⌨️ Type Question", "🎙️ Voice-to-Text"], horizontal=True)

    c1, c2, c3 = st.columns([4.8, 1.3, 1.2])
    with c1:
        user_q = st.text_input("Your Question:", key=f"q_{st.session_state.reset_id}")
    with c2:
        st.write(""); st.write("")
        search_btn = st.button("🔍 Search", use_container_width=True)
    with c3:
        st.write(""); st.write("")
        st.button("🔄 Reset", on_click=do_reset, use_container_width=True)

    b64_box = ""
    if q_mode == "🎙️ Voice-to-Text":
        b64_box = st.text_input("audio_b64", key=f"b64_{st.session_state.reset_id}", label_visibility="collapsed")
        st.markdown("""<style>div[data-testid="stTextInput"]:has(input[aria-label="audio_b64"]){display:none;}</style>""", unsafe_allow_html=True)
        components.html("""
        <div style="font-family:sans-serif;">
          <button id="b" onclick="toggleMic()" style="background:linear-gradient(135deg,#4F46E5,#2563EB);color:#fff;border:none;padding:9px 20px;border-radius:8px;font-weight:600;cursor:pointer;font-size:13px;">🎙️ Speak</button>
          <div id="s" style="margin-top:8px;font-size:14px;color:#1E293B;font-weight:500;">Click Speak → speak clearly → click Speak again (or wait 2.5s)</div>
        </div>
        <script>
        let mr=null, sr=null, chunks=[], tmr=null, liveTxt='';
        function setReact(el, val){
          const last = el.value; el.value = val;
          const ev = new Event('input', {bubbles:true});
          if(el._valueTracker) el._valueTracker.setValue(last);
          el.dispatchEvent(ev);
        }
        async function toggleMic(){
          const b=document.getElementById('b'), s=document.getElementById('s');
          if(mr && mr.state==='recording'){ mr.stop(); if(sr) try{sr.stop();}catch(e){} return; }
          const stream = await navigator.mediaDevices.getUserMedia({audio:true});
          chunks=[]; liveTxt='';
          mr = new MediaRecorder(stream);
          mr.ondataavailable = e => { if(e.data.size>0) chunks.push(e.data); };
          mr.onstop = () => {
            clearTimeout(tmr);
            stream.getTracks().forEach(t=>t.stop());
            b.style.background='linear-gradient(135deg,#4F46E5,#2563EB)'; b.innerText='🎙️ Speak';
            const blob = new Blob(chunks, {type:'audio/webm'});
            const reader = new FileReader();
            reader.onloadend = () => {
              const b64 = reader.result.split(',')[1];
              const hidden = window.parent.document.querySelector('input[aria-label="audio_b64"]');
              if(hidden) setReact(hidden, b64);
            };
            reader.readAsDataURL(blob);
          };
          const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
          if(SR){
            sr = new SR(); sr.lang='en-US'; sr.continuous=true; sr.interimResults=true;
            sr.onresult = e => {
              let t=''; for(let i=0;i<e.results.length;i++) t += e.results[i][0].transcript + ' ';
              liveTxt = t.trim(); s.innerText = '🗣️ ' + liveTxt;
              clearTimeout(tmr); tmr = setTimeout(()=>{ if(mr && mr.state==='recording'){ mr.stop(); try{sr.stop();}catch(err){} } }, 2500);
            };
          }
          mr.start();
          if(sr) try{sr.start();}catch(e){}
          b.style.background='#059669'; b.innerText='🟢 Listening...'; s.innerText='🎙️ Listening...';
        }
        </script>""", height=72)

    if b64_box.strip() and q_mode == "🎙️ Voice-to-Text":
        if not groq_key.strip():
            st.error("Enter Groq API Key in sidebar first!")
        else:
            exact_spoken = whisper_from_b64(groq_key, b64_box.strip())
            st.info(f"🗣️ **Heard:** `{exact_spoken}`")
            user_q = exact_spoken

    if (search_btn or user_q.strip()) and user_q.strip():
        qw = [w.rstrip('s') for w in re.findall(r'\w+', user_q.lower()) if len(w) > 1 and w not in STOP]
        if not qw:
            qw = [w for w in re.findall(r'\w+', user_q.lower()) if len(w) > 1]
        kw = np.array([sum(1 for w in qw if re.search(rf'\b{re.escape(w)}s?\b', c["text"].lower())) / max(1, len(qw)) for c in chunks])
        scores = 0.5 * (embs @ load_embedder().encode([user_q], normalize_embeddings=True)[0]) + 0.5 * kw
