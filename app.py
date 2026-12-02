import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re

st.set_page_config(page_title="Document Q&A Assistant (RAG)", page_icon="📚", layout="centered")

st.title("📚 Document Q&A Assistant (7-Step Naive RAG Pipeline)")
st.write("Chunk documents, retrieve top-K context chunks via vector similarity, and extract concise, exact grounded answers with strict hallucination guardrails.")

DEFAULT_BOOKNOOK_DOC = """BookNook was founded in 2015 as a small online bookstore specializing in independent and self-published authors. Today we carry over 40,000 titles across fiction, non-fiction, and children's books, and our mission is to help readers discover books they won't find on the shelves of big chain stores.

Standard shipping takes 3 to 5 business days and is free on orders over $30. Orders under $30 have a flat shipping fee of $4.99. We also ship internationally to over 20 countries, with delivery times of 7 to 14 business days depending on the destination.

We accept returns within 30 days of delivery, as long as the book is in its original condition. Refunds are issued to the original payment method and typically appear within 5 to 7 business days after we receive the returned item. Digital e-book purchases are non-refundable.

BookNook Plus is our paid membership program, priced at $39 per year. Members get free shipping on every order regardless of amount, early access to pre-orders, and a permanent 10% discount on all print books.

Our customer support team is available Monday through Saturday, 9:00 AM to 6:00 PM. You can reach us by email at support@booknook.com, through live chat on our website, or by phone at 1-800-555-0199."""

STOP_WORDS = {
    "what", "is", "the", "of", "in", "a", "an", "for", "to", "how", "do", "does",
    "are", "your", "did", "with", "when", "where", "who", "which", "much", "many",
    "long", "take", "get", "can", "my", "her", "his", "their", "jashnavi", "jashnavis",
    "just", "me", "tell", "about", "please"
}

def chunk_text(text, source_name="BookNook_Policy.txt", chunk_size=350, overlap=50):
    if chunk_size >= 250:
        paragraphs = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
        chunks = []
        for p in paragraphs:
            if len(p) <= chunk_size + 100:
                chunks.append({"source": source_name, "text": p})
            else:
                start = 0
                while start < len(p):
                    piece = p[start:start + chunk_size].strip()
                    if piece:
                        chunks.append({"source": source_name, "text": piece})
                    start += max(1, chunk_size - overlap)
        return chunks
    else:
        clean_txt = re.sub(r"\s+", " ", text).strip()
        chunks = []
        start = 0
        while start < len(clean_txt):
            piece = clean_txt[start:start + chunk_size].strip()
            if piece:
                chunks.append({"source": source_name, "text": piece})
            start += max(1, chunk_size - min(overlap, chunk_size // 2))
        return chunks

def get_keywords(question):
    return [w for w in re.findall(r"[a-zA-Z0-9]+", question.lower()) if w not in STOP_WORDS and len(w) > 1]

def extract_exact_answer(question, top_chunks):
    q_tokens = get_keywords(question)
    combined = "\n".join(c["text"] for c in top_chunks)
    combined_low = combined.lower()

    # Strict Hallucination Guardrail:
    # 1. Must have keywords, and EVERY keyword in the question must appear in the context
    if not q_tokens or not all(re.search(rf"\b{re.escape(t)}\b", combined_low) for t in q_tokens):
        return None

    segments = [
        s.strip(" -•")
        for s in re.split(r"(?<=[.!?])\s+|\n+|•|;", combined)
        if len(s.strip(" -•")) > 4
    ]
    if not segments:
        return None

    # 2. The chosen segment itself must contain all keywords AND have a clean fact/value (not just a header/email)
    valid_segments = [
        s for s in segments
        if all(re.search(rf"\b{re.escape(t)}\b", s.lower()) for t in q_tokens)
        and "@" not in s
        and "linkedin.com" not in s.lower()
    ]
    if not valid_segments:
        return None

    def score_seg(seg):
        s_low = seg.lower()
        return sum(10 for t in q_tokens if re.search(rf"\b{re.escape(t)}\b", s_low))

    best_seg = max(valid_segments, key=score_seg)
    sub_clauses = [c.strip() for c in re.split(r"\(|\)|,", best_seg) if len(c.strip()) > 3]
    if len(sub_clauses) > 1:
        best_clause = max(sub_clauses, key=score_seg)
        if score_seg(best_clause) >= score_seg(best_seg) and score_seg(best_clause) > 0:
            return best_clause

    return best_seg

with st.sidebar:
    st.header("⚙️ RAG Hyperparameters")
    chunk_size = st.slider("Chunk Size (characters)", min_value=50, max_value=500, value=350, step=50)
    chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=100, value=50, step=10)
    top_k = st.slider("Top-K Retrieved Chunks (k)", min_value=1, max_value=4, value=2)

st.subheader("1️⃣ Knowledge Base Source (Built-in BookNook Doc or Upload PDF/TXT)")
source_mode = st.radio(
    "Choose Document Source:",
    ["Use Built-in BookNook Knowledge Base (5 Chunks)", "Upload Custom PDF / TXT Document(s)"],
    horizontal=True
)

all_chunks = []
if source_mode == "Use Built-in BookNook Knowledge Base (5 Chunks)":
    all_chunks = chunk_text(DEFAULT_BOOKNOOK_DOC, source_name="BookNook_Knowledge_Base.txt", chunk_size=chunk_size, overlap=chunk_overlap)
    with st.expander(f"📄 View Indexed Knowledge Base Chunks ({len(all_chunks)} Chunks)"):
        for idx, c in enumerate(all_chunks):
            st.markdown(f"**--- Chunk {idx} ---**")
            st.write(c["text"])
else:
    uploaded_files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    if uploaded_files:
        for f in uploaded_files:
            if f.name.lower().endswith(".pdf"):
                reader = PdfReader(f)
                full_txt = "\n\n".join(page.extract_text() or "" for page in reader.pages)
            else:
                full_txt = f.read().decode("utf-8", errors="ignore")
            all_chunks.extend(chunk_text(full_txt, source_name=f.name, chunk_size=chunk_size, overlap=chunk_overlap))
        if all_chunks:
            st.success(f"Split **{len(uploaded_files)}** document(s) into **{len(all_chunks)}** overlapping chunks!")

if all_chunks:
    corpus = [c["text"] for c in all_chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_vectors = vectorizer.fit_transform(corpus)

    st.subheader("2️⃣ Ask a Question (with Grounding & Hallucination Guardrail)")
    sample_q = st.selectbox(
        "Quick Sample Questions (from Colab Notebook):",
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

        st.subheader("💡 Grounded RAG Answer")
        exact_ans = extract_exact_answer(user_q, [all_chunks[i] for i in top_indices]) if best_score >= 0.15 else None
        if not exact_ans:
            st.warning("**Answer:** I don't know — the answer is not in the provided document context.")
        else:
            st.success(f"**Answer:** {exact_ans}")

        st.subheader(f"🔍 Top-{k_val} Retrieved Context Chunks (Vector Similarity)")
        for rank, idx in enumerate(top_indices, 1):
            st.markdown(f"**Rank {rank}** — Source: `{all_chunks[idx]['source']}` | Similarity Score: `{scores[idx]:.2f}`")
            st.caption(all_chunks[idx]["text"])
