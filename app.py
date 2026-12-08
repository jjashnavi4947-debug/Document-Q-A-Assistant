import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.pipeline import FeatureUnion
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
from groq import Groq

st.set_page_config(page_title="Voice & Text Document Q&A (RAG)", page_icon="🎙️", layout="centered")

st.title("🎙️ Voice & Text Document Q&A Assistant (RAG)")
st.write("Upload any PDF/TXT or use the built-in BookNook document—type OR speak your question to get exact grounded answers.")

DEFAULT_BOOKNOOK_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books, and our mission is to help readers discover books they won't find on the shelves of big chain stores.

Standard shipping takes 3 to 5 business days and is free on orders over $30. Orders under $30 have a flat shipping fee of $4.99. We also ship internationally to over 20 countries, with delivery times of 7 to 14 business days depending on the destination.

We accept returns within 30 days of delivery, as long as the book is in its original condition. Refunds are issued to the original payment method and typically appear within 5 to 7 business days after we receive the returned item. Digital e-book purchases are non-refundable.

BookNook Plus is our paid membership program, priced at $39 per year. Members get free shipping on every order regardless of amount, early access to pre-orders, and a permanent 10% discount on all print books.

Our customer support team is available Monday through Saturday, 9:00 AM to 6:00 PM. You can reach us by email at support@booknook.com, through live chat on our website, or by phone at 1-800-555-0199."""

NOISE_WORDS = [
    "what", "are", "the", "a", "an", "of", "to", "in", "for", "on", "with",
    "how", "would", "you", "do", "does", "did", "can", "could", "should",
    "between", "and", "or", "it", "its", "this", "that", "there", "their",
    "from", "by", "at", "as", "be", "been", "being", "have", "has", "had",
    "give", "explain", "tell", "me", "example", "meaning", "define"
]

def chunk_text(text, source_name="BookNook_Policy.txt", chunk_size=900, overlap=150):
    blocks = re.split(r'(?=\nQ\d+\.|\nTask \d+:)', text.strip())
    chunks = []
    for b in blocks:
        b = b.strip()
        if not b:
            continue
        if len(b) <= chunk_size:
            chunks.append({"source": source_name, "text": b})
        else:
            start = 0
            while start < len(b):
                piece = b[start:start + chunk_size].strip()
                if piece:
                    chunks.append({"source": source_name, "text": piece})
                start += max(1, chunk_size - overlap)
    return chunks

def get_active_text_model(client):
    models = [m.id for m in client.models.list().data]
    llama_models = [
        m for m in models
        if "llama" in m.lower()
        and "guard" not in m.lower()
        and "vision" not in m.lower()
    ]
    if llama_models:
        return llama_models[0]
    other_models = [
        m for m in models
        if any(k in m.lower() for k in ["gemma", "mixtral", "qwen", "deepseek"])
        and "guard" not in m.lower()
    ]
    return other_models[0] if other_models else "llama-3.3-70b-versatile"

def transcribe_voice(api_key, audio_file):
    client = Groq(api_key=api_key.strip())
    transcription = client.audio.transcriptions.create(
        file=(audio_file.name, audio_file.getvalue()),
        model="whisper-large-v3-turbo",
        temperature=0.0
    )
    return transcription.text.strip()

def ask_groq_llm(api_key, question, context):
    client = Groq(api_key=api_key.strip())
    active_model = get_active_text_model(client)
    system_prompt = (
        "You are an intelligent semantic document Q&A assistant. Understand the user's intent and meaning—even if there are spelling mistakes, typos, UK/US spelling differences, or paraphrased wording.\n"
        "Answer ONLY using the facts and code present in the provided Context.\n"
        "STRICT OUTPUT FORMAT:\n"
        "1. If the Context contains code for the asked concept: give 1 short sentence + ONLY the exact code block in python fences. Do NOT add extra examples.\n"
        "2. If the Context has NO code (theory/meaning question): give ONLY the exact direct answer in 1-2 short sentences. Do NOT invent code.\n"
        "3. If the Context does not contain information semantically related to the user's question, reply ONLY with: I don't know."
    )
    completion = client.chat.completions.create(
        model=active_model,
        temperature=0.0,
        max_tokens=350,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ]
    )
    return completion.choices[0].message.content.strip()

with st.sidebar:
    st.header("🔑 Groq API Key")
    default_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    groq_key = st.text_input("Enter Groq API Key (gsk_...):", value=default_key, type="password")
    top_k = st.slider("Top-K Chunks (k)", min_value=1, max_value=5, value=4)

source_mode = st.radio(
    "Choose Document Source:",
    ["Use Built-in BookNook Knowledge Base", "Upload Custom PDF / TXT Document(s)"],
    horizontal=True
)

all_chunks = []
if source_mode == "Use Built-in BookNook Knowledge Base":
    all_chunks = chunk_text(DEFAULT_BOOKNOOK_DOC)
else:
    uploaded_files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    if uploaded_files:
        for f in uploaded_files:
            if f.name.lower().endswith(".pdf"):
                reader = PdfReader(f)
                full_txt = "\n\n".join(page.extract_text() or "" for page in reader.pages)
            else:
                full_txt = f.read().decode("utf-8", errors="ignore")
            all_chunks.extend(chunk_text(full_txt, source_name=f.name))
        if all_chunks:
            st.success(f"Indexed **{len(uploaded_files)}** file(s) into **{len(all_chunks)}** chunks!")

if all_chunks:
    corpus = [c["text"] for c in all_chunks]
    vectorizer = FeatureUnion([
        ("words", TfidfVectorizer(
            stop_words=NOISE_WORDS,
            token_pattern=r"[a-zA-Z0-9_]+|==|!=|<=|>=",
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("chars", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True
        ))
    ])
    tfidf_matrix = vectorizer.fit_transform(corpus)

    use_semantic = tfidf_matrix.shape[0] > 15 and tfidf_matrix.shape[1] > 50
    if use_semantic:
        n_comp = min(80, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        doc_sem = normalize(svd.fit_transform(tfidf_matrix))

    input_mode = st.radio("How do you want to ask?", ["⌨️ Type Question", "🎙️ Speak Question (Voice)"], horizontal=True)

    user_q = ""
    if input_mode == "⌨️ Type Question":
        sample_q = st.selectbox(
            "Quick Sample Questions:",
            [
                "Type my own question...",
                "How long does shipping take?",
                "What's your return policy?",
                "What do I get with BookNook Plus?",
                "What are your customer support hours?",
                "What is the capital of France?"
            ]
        )
        user_q = st.text_input("Enter your question:", value="" if sample_q == "Type my own question..." else sample_q)
    else:
        audio_val = st.audio_input("Click the mic and speak your question:")
        if audio_val is not None:
            if not groq_key.strip():
                st.error("Please enter your Groq API Key (gsk_...) in the left sidebar first!")
            else:
                try:
                    with st.spinner("Transcribing your voice with Whisper..."):
                        user_q = transcribe_voice(groq_key, audio_val)
                    st.info(f"🗣️ **You asked:** {user_q}")
                except Exception as e:
                    st.error(f"Voice Transcription Error: {e}")

    if user_q.strip():
        q_tfidf = vectorizer.transform([user_q])
        lex_scores = cosine_similarity(q_tfidf, tfidf_matrix).flatten()
        if use_semantic:
            q_sem = normalize(svd.transform(q_tfidf))
            sem_scores = (doc_sem @ q_sem.T).flatten()
            scores = 0.6 * lex_scores + 0.4 * sem_scores
        else:
            scores = lex_scores

        k_val = min(top_k, len(all_chunks))
        top_indices = np.argsort(scores)[::-1][:k_val]
        best_score = scores[top_indices[0]]

        if best_score < 0.04:
            st.warning("**Answer:** I don't know — the answer is not in the provided document context.")
        elif not groq_key.strip():
            st.error("Please enter your Groq API Key (gsk_...) in the left sidebar!")
        else:
            context_text = "\n\n".join(all_chunks[i]["text"] for i in top_indices)
            try:
                with st.spinner("Generating semantic grounded answer..."):
                    ans = ask_groq_llm(groq_key, user_q, context_text)
                if "i don't know" in ans.lower():
                    st.warning(f"**Answer:**\n\n{ans}")
                else:
                    st.success(f"**Answer:**\n\n{ans}")
            except Exception as e:
                st.error(f"Groq API Error: {e}")

        st.subheader(f"🔍 Top-{k_val} Retrieved Source Chunks")
        for rank, idx in enumerate(top_indices, 1):
            st.markdown(f"**Rank {rank}** — {all_chunks[idx]['source']} (Score: {scores[idx]:.2f})")
