import streamlit as st
import streamlit.components.v1 as components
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

STOP = {"what", "does", "the", "do", "is", "are", "how", "why", "wild", "while", "lose", "use", "used", "using", "instead", "when", "where", "which", "who", "a", "an", "in", "on", "of", "to", "for", "with", "and", "or", "can", "you", "explain", "tell", "me", "about", "define", "meaning", "only", "difference", "between"}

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
    return [m.id for m in client.models.list().data if not any(x in m.id.lower() for x in ["whisper", "guard", "vision", "tts", "playai", "qwen"])]

def clean_query(key, q):
    client = Groq(api_key=key.strip())
    sys = (
        "You are a speech-to-text autocorrector for Python, NumPy, Pandas, SQL, Machine Learning, and AI Engineering questions. "
        "Fix phonetic mishearings based on context (e.g., 'wild lose numpy' -> 'why use numpy', 'rock/rack/rag' -> 'RAG', 'elm/allen/yellamma' -> 'LLM', 'grok/grog' -> 'Groq', 'vizag/vijyak' -> 'Vizag', 'num pie' -> 'NumPy'). "
        "Return ONLY the corrected clean question, nothing else."
    )
    for m in get_models(client):
        try:
            r = client.chat.completions.create(model=m, temperature=0.0, max_tokens=45, messages=[{"role": "system", "content": sys}, {"role": "user", "content": q}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return q

def ask_groq(key, q, ctx):
    client = Groq(api_key=key.strip())
    sys = (
        "Answer ONLY using facts from Context. NEVER repeat the question or question number (like Q2), NEVER use outside general knowledge, and NEVER write 'However, I can provide...'.\n"
        "1. If Context has code for the question: output ONLY the exact ```python ``` block.\n"
        "2. If Context explains the concept (even with different phrasing, like 'NumPy array vs Python list' for 'why use numpy instead of python lists'): output ONLY 1-2 crisp sentences from Context.\n"
        "3. If Context has NO relevant answer at all, output ONLY: I don't know, this isn't in the document."
    )
    for m in get_models(client):
        try:
            r = client.chat.completions.create(model=m, temperature=0.0, max_tokens=200, messages=[{"role": "system", "content": sys}, {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {q}"}])
            if r.choices[0].message.content.strip():
                return r.choices[0].message.content.strip()
        except Exception:
            continue
    return "I don't know, this isn't in the document."

with st.sidebar:
    st.header("🔑 Groq API Key")
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", type="password")
    top_k = st.slider("Top-K Chunks", 5, 12, 10)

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

    if q_mode == "🎙️ Voice-to-Text":
        components.html("""
        <div style="font-family:sans-serif;">
          <button id="b" onclick="go()" style="background:linear-gradient(135deg,#4F46E5,#2563EB);color:#fff;border:none;padding:9px 18px;border-radius:8px;font-weight:600;cursor:pointer;font-size:13px;">🎙️ Speak Now</button>
          <div id="s" style="margin-top:8px;font-size:14px;color:#1E293B;font-weight:500;">Click Speak Now and speak clearly...</div>
        </div>
        <script>
        let rec=null, tmr=null;
        function fillReact(box, val){
          const lastVal = box.value;
          box.value = val;
          const event = new Event('input', { bubbles: true });
          const tracker = box._valueTracker;
          if (tracker) tracker.setValue(lastVal);
          box.dispatchEvent(event);
        }
        function go(){
          const b=document.getElementById('b'), s=document.getElementById('s');
          if(rec){try{rec.stop();}catch(e){}return;}
          const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
          if(!SR){s.innerText='Use Chrome/Edge';return;}
          rec=new SR(); rec.lang='en-US'; rec.continuous=true; rec.interimResults=true;
          b.style.background='#059669'; b.innerText='🟢 Listening...'; s.innerText='🎙️ Listening...';
          let parts=[], inter='';
          rec.onresult=(e)=>{
            inter='';
            for(let i=e.resultIndex;i<e.results.length;i++){
              if(e.results[i].isFinal) parts.push(e.results[i][0].transcript.trim());
              else inter+=e.results[i][0].transcript;
            }
            s.innerText='🗣️ '+(parts.join(' ')+' '+inter).trim();
            clearTimeout(tmr); tmr=setTimeout(()=>{try{rec.stop();}catch(err){}},2000);
          };
          rec.onend=()=>{
            clearTimeout(tmr); b.style.background='linear-gradient(135deg,#4F46E5,#2563EB)'; b.innerText='🎙️ Speak Now'; rec=null;
            const txt=(parts.join(' ')+' '+inter).trim();
            if(txt){
              s.innerText='✅ '+txt;
              const box=[...window.parent.document.querySelectorAll('input[type="text"]')].pop();
              if(box){
                box.focus();
                fillReact(box, txt);
                const btn=[...window.parent.document.querySelectorAll('button')].find(x=>x.innerText.includes('Search'));
                setTimeout(()=>{if(btn)btn.click();},200);
              }
            }
          };
          rec.start();
        }
        </script>""", height=72)

    if (search_btn or user_q.strip()) and user_q.strip():
        final_q = clean_query(groq_key, user_q) if (groq_key.strip() and q_mode == "🎙️ Voice-to-Text") else user_q
        qw = [w.rstrip('s') for w in re.findall(r'\w+', final_q.lower()) if len(w) > 1 and w not in STOP]
        if not qw:
            qw = [w for w in re.findall(r'\w+', final_q.lower()) if len(w) > 1]
        kw = np.array([sum(1 for w in qw if re.search(rf'\b{re.escape(w)}s?\b', c["text"].lower())) / max(1, len(qw)) for c in chunks])
        scores = 0.45 * (embs @ load_embedder().encode([final_q], normalize_embeddings=True)[0]) + 0.55 * kw
        top = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
        if scores[top[0]] < 0.12:
            st.warning("**Answer:** I don't know, this isn't in the document.")
        elif not groq_key.strip():
            st.error("Enter Groq API Key in sidebar!")
        else:
            ans = ask_groq(groq_key, final_q, "\n\n".join(chunks[i]["text"] for i in top))
            if "i don't know" in ans.lower():
                st.warning(f"**Answer:** {ans}")
            else:
                st.success(f"**Answer:**\n\n{ans}")
        st.subheader("🔍 Top Matched Sections")
        for r, i in enumerate(top[:4], 1):
