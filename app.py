import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from groq import Groq

st.set_page_config(page_title="Document Q&A Assistant (RAG)", page_icon="📚", layout="centered")

st.title("📚 Document Q&A Assistant (RAG + Groq LLM)")
st.write("Upload any PDF/TXT or use the built-in BookNook document, retrieve relevant chunks, and get exact grounded answers.")

DEFAULT_BOOKNOOK_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books, and our mission is to help readers discover books they won't find on the shelves of big chain stores.

Standard shipping takes 3 to 5 business days and is free on orders over \$30. Orders under \$30 have a flat shipping fee of \$4.99. We also ship internationally to over 20 countries, with delivery times of 7 to 14 business days depending on the destination.

We accept returns within 30 days of delivery, as long as the book is in its original condition. Refunds are issued to the original payment method and typically appear within 5 to 7 business days after we receive the returned item. Digital e-book purchases are non-refundable.

BookNook Plus is our paid membership program, priced at \$39 per year. Members get free shipping on every order regardless of amount, early access to pre-orders, and a permanent 10% discount on all print books.

Our customer support team is available Monday through Saturday, 9:00 AM to 6:00 PM. You can reach us by email at support@booknook.com, through live chat on our website, or by phone at 1-800-555-0199."""

def chunk_text(text, source_name="BookNook_Policy.txt", chunk_size=1000, overlap=150):
    paragraphs = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) + 2 <= chunk_size:
            current = f"{current}\n\n{p}".strip()
        else:
            if current:
                chunks.append({"source": source_name, "text": current})
            if len(p) <= chunk_size:
                current = p
            else:
                start = 0
                while start < len(p):
                    piece = p[start:start + chunk_size].strip()
                    if piece:
                        chunks.append({"source": source_name, "text": piece})
                    start += max(1, chunk_size - overlap)
                current = ""
    if current:
        chunks.append({"source": source_name, "text": current})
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

def ask_groq_llm(api_key, question, context):
    client = Groq(api_key=api_key.strip())
    active_model = get_active_text_model(client)
    system_prompt = (
        "You are a strict, thorough document Q&A assistant. Answer the user's question completely "
        "using ONLY the information and code present in the provided Context. "
        "MANDATORY RULE: Whenever the Context contains ANY Python/SQL code, function, formula, or code example "
        "related to the user's question, you MUST reproduce the ENTIRE code block verbatim inside ```python ``` fences "
        "along with the explanation from the Context. Never omit or summarize code. "
        "Do NOT guess or use outside knowledge. "
        "If the Context does not contain the answer to the user's question, reply ONLY with: I don't know."
    )
    completion = client.chat.completions.create(
        model=active_model,
        temperature=0.0,
        max_tokens=500,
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
    top_k = st.slider("Top-K Chunks (k)", min_value=1, max_value=4, value=4)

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
    vectorizer = TfidfVectorizer(stop_words=None, token_pattern=r"\S+", ngram_range=(1, 2))
    doc_vectors = vectorizer.fit_transform(corpus)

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

    if user_q.strip():
        q_vec = vectorizer.transform([user_q])
        scores = cosine_similarity(q_vec, doc_vectors).flatten()
        k_val = min(top_k, len(all_chunks))
        top_indices = np.argsort(scores)[::-1][:k_val]
        best_score = scores[top_indices[0]]

        if best_score < 0.03:
            st.warning("**Answer:** I don't know — the answer is not in the provided document context.")
        elif not groq_key.strip():
            st.error("Please enter your Groq API Key (gsk_...) in the left sidebar!")
        else:
            context_text = "\n\n".join(all_chunks[i]["text"] for i in top_indices)
            try:
                with st.spinner("Generating exact grounded answer..."):
                    ans = ask_groq_llm(groq_key, user_q, context_text)
                if "i don't know" in ans.lower():
                    st.warning(f"**Answer:**\n\n{ans}")
                else:
                    st.success(f"**Answer:**\n\n{ans}")
            except Exception as e:
                st.error(f"Groq API Error: {e}")

        st.subheader(f"🔍 Top-{k_val} Retrieved Source Chunks")
        for rank, idx in enumerate(top_indices, 1):
            st.markdown(f"**Rank {rank}** — `{all_chunks[idx]['source']}` (Score: `{scores[idx]:.2f}`)")
            st.caption(all_chunks[idx]["text"])
