import faiss
import pickle
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import streamlit as st
from scipy.spatial.distance import cdist
from verification import verify_answer
from cache import QueryCache, ArticleCache, CAGLayer
import time
# =========================
# Paths
# =========================

VECTOR_DB_PATH = Path(r"D:\Graduation Project\src\chat_1\backend\Data\vector_db\faiss_index_muffakir.bin")
METADATA_PATH  = Path(r"D:\Graduation Project\src\chat_1\backend\Data\vector_db\metadata_muffakir.pkl")
# Instantiate once per process (module-level singletons, mirrors how
# index/metadata are loaded once via @st.cache_resource)
_query_cache = QueryCache(max_size=500, sim_threshold=0.93)
_article_cache = ArticleCache(max_hot_articles=200, promote_every=50)
_cag = CAGLayer(_query_cache, _article_cache)

# =========================
# Load FAISS + Metadata
# =========================
@st.cache_resource
def load_vector_db():
    index = faiss.read_index(str(VECTOR_DB_PATH))
    with open(METADATA_PATH, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

# =========================
# Load Embedding Model
# =========================
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("mohamed2811/Muffakir_Embedding", device="cpu")

# =========================
# Load Generation Model
# =========================
@st.cache_resource
def load_generation_model(model_choice):
    # if model_choice == "qwen":
    #         model_name = "Qwen/Qwen2.5-3B-Instruct"
    #         tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    #         model = AutoModelForCausalLM.from_pretrained(model_name,
    #                                                     device_map="auto",
    #                                                     torch_dtype=torch.float16,
    #                                                     trust_remote_code=True)
    #         return pipeline("text-generation",
    #                         model=model,
    #                         tokenizer=tokenizer,
    #                         max_new_tokens=220,
    #                         do_sample=False,
    #                         temperature=0.0)
    # else:
            from langchain_community.llms import Ollama
            return Ollama(model=model_choice ,temperature=0.0,top_p= 0.1,
                    num_predict= 600
                          )

# =========================
# Embedding & Intent
# =========================
def embed_text(text, model):
    return model.encode(text, convert_to_numpy=True, normalize_embeddings=True)

def infer_intent(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["عقوبة", "يعاقب", "الحبس", "الغرامة"]):
        return "penalty"
    if any(w in q for w in ["تعريف", "ما هو", "مفهوم"]):
        return "definition"
    if any(w in q for w in ["إجراءات", "كيف", "متى"]):
        return "procedure"
    return "general"

# =========================
# Retrieval with Multi-Similarity & Reranking
# =========================
def retrieve_candidates(query, index, metadata, emb_model, top_n=30,
                         min_score=0.35, use_cache=True):
    q_vec = embed_text(query, emb_model).reshape(-1).astype(np.float32)

    # ---- Tier 1: exact/near-duplicate query cache ----
    if use_cache:
        t0 = time.perf_counter()
        cached = _query_cache.get(query, q_vec)
        if cached is not None:
            _cag.record_latency("cache_hit", time.perf_counter() - t0)
            return cached["retrieved"]

    # ---- Tier 2: hot-article sub-index (fast pre-check) ----
    if use_cache:
        t0 = time.perf_counter()
        hot_results = _article_cache.search_hot(q_vec, top_n=top_n, min_score=min_score)
        hot_elapsed = time.perf_counter() - t0
        if hot_results:
            _cag.record_latency("hot_hit", hot_elapsed)
            # Still record into query cache so an identical future query
            # skips even the hot-index check next time.
            _query_cache.put(query, q_vec, {"retrieved": hot_results})
            return hot_results

    # ---- Tier 3: full FAISS search (fallback / cache miss) ----
    t0 = time.perf_counter()
    D, I = index.search(q_vec.reshape(1, -1), min(top_n, index.ntotal))
    results = []
    for idx, score in zip(I[0], D[0]):
        if score < min_score:
            continue
        meta = metadata[idx].copy()
        meta["_score"] = float(score)
        results.append(meta)
    results.sort(key=lambda x: x["_score"], reverse=True)
    full_elapsed = time.perf_counter() - t0
    _cag.record_latency("full_search", full_elapsed)

    # ---- Populate both cache tiers from this real search ----
    if use_cache:
        for r in results:
            _article_cache.record_retrieval(r, q_vec)
        _query_cache.put(query, q_vec, {"retrieved": results})

    return results
# =========================
# Filter by Intent
# =========================
def filter_by_intent(results, intent):
    if intent == "penalty":
        filtered = [r for r in results if r.get("topic") == "penalty"]
        return filtered if filtered else results[:10]
    return results[:10]

# =========================
# Group by Article
# =========================
def group_by_article(chunks):
    grouped = defaultdict(list)
    for c in chunks:
        key = (c["law_name"], c["article_number"])
        grouped[key].append(c["text"])
    articles = []
    for (law, article), texts in grouped.items():
        articles.append({
            "law_name": law,
            "article_number": article,
            "text": "\n".join(texts)
        })
    return articles

# =========================
# Build Smart Context
# =========================
def build_legal_context(articles, max_chars=2000):
    context = ""
    for art in articles:
        block = f"{art['law_name']} – {art['article_number']}:\n{art['text']}\n\n"
        if len(context) + len(block) > max_chars:
            break
        context += block
    return context

# =========================
# Generate Answer with Guard
# =========================
# rag.py — at top, add:
from verification import verify_answer, apply_verification_policy

# ... existing imports stay the same ...

def generate_answer(generator, context, question, sources, articles=None, policy="warn", allow_regenerate=True):
    """
    articles: list of dicts with law_name/article_number/text — used for
              citation verification. If None, falls back to `sources`.
    policy: "warn" | "strip" | "block"
    allow_regenerate: if True and unsupported claims found, try ONE
                       regeneration pass with a stricter instruction.
    """
    prompt = f"""
أنت مساعد قانوني مصري.

⚠️ قواعد إلزامية:
- استخدم النصوص التالية فقط.
- لا تذكر أي مادة أو عقوبة غير موجودة.
- إذا لم تجد نصًا صريحًا، اكتب حرفيًا:
  "لا يوجد نص صريح في المصادر المرفقة يحدد ذلك."

النصوص القانونية:
{context}

السؤال:
{question}

الإجابة القانونية:
"""
    if not sources:
        return {
            "answer": "❌ لا يوجد نص قانوني صريح في قاعدة البيانات.",
            "verification": None,
        }

    def _call_model(p):
        try:
            if hasattr(generator, "__call__"):
                out = generator(p)
                if isinstance(out, list) and "generated_text" in out[0]:
                    return out[0]["generated_text"].split("الإجابة القانونية:")[-1].strip()
                return str(out)
            else:
                return generator.invoke(p)
        except Exception as e:
            return f"❌ خطأ أثناء التوليد: {str(e)}"

    answer = _call_model(prompt)

    # --- NEW: citation verification ---
    verification_articles = articles if articles is not None else sources
    report = verify_answer(answer, verification_articles)

    if not report["is_fully_supported"] and allow_regenerate:
        # One retry with a stricter prompt, telling the model exactly
        # what it got wrong.
        retry_prompt = prompt + (
            f"\n\n[ملاحظة للنظام: الإجابة السابقة كانت: \"{answer}\" "
            f"وتضمنت أرقام مواد غير موجودة في النصوص أعلاه: "
            f"{report['unsupported_articles']}. " 
        )
        answer = _call_model(retry_prompt)
        report = verify_answer(answer, verification_articles)

    final_answer = apply_verification_policy(answer, report, policy=policy)

    return {
        "answer": final_answer,
        "verification": report,
    }


# =========================
# Streamlit UI
# =========================
st.markdown("""
<style>
/* الاتجاه العام */
html, body, .stApp {
    direction: rtl;
    text-align: right;
    font-family: "Segoe UI", Tahoma, Arial;
}

/* الكونتينر الأساسي */
.block-container {
    direction: rtl;
    text-align: right;
}

/* الماركداون */
.stMarkdown, .stMarkdown p, .stMarkdown div, st.title, st.subheader {
    direction: rtl;
    text-align: right;
}

/* القوائم */
.stMarkdown ul,
.stMarkdown ol {
    direction: rtl;
    text-align: right;
    padding-right: 1.5rem;
    padding-left: 0;
}

/* عناصر القوائم */
.stMarkdown li {
    direction: rtl;
    text-align: right;
}

/* الـ TextArea */
textarea {
    direction: rtl !important;
    text-align: right !important;
}

/* الـ Expander */
.stExpander {
    direction: rtl;
    text-align: right;
}

/* صندوق الإجابة */
.answer-box {
    direction: rtl;
    text-align: right;
    background-color: #111;
    padding: 15px;
    border-radius: 10px;
    line-height: 1.9;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="⚖️ المساعد القانوني المصري", layout="wide")
st.title("⚖️ المساعد القانوني المصري")
st.markdown("<center style='color:gray'>مشروع تخرج – جامعة القاهرة</center>", unsafe_allow_html=True)

index, metadata = load_vector_db()
emb_model = load_embedding_model()
model_choice = st.selectbox(
    "🤖 اختر نموذج الإجابة:",
    ["qwen", "gemma3:4b", "llama3:8b"]
)
gen_model = load_generation_model(model_choice)
similarity_type = st.selectbox("🧩 اختر نوع الـ similarity:", ["cosine", "euclidean", "manhattan"])
query = st.text_area("📝 اكتب سؤالك القانوني:", height=100)

if st.button("📨 إرسال"):
    if query.strip():

        with st.spinner("🔍 جاري التحليل القانوني..."):

            intent = infer_intent(query)

            candidates = retrieve_candidates(
                query, index, metadata, emb_model,
                similarity_type=similarity_type
            )

            filtered = filter_by_intent(candidates, intent)

            articles = group_by_article(filtered)

            context = build_legal_context(articles)

            result = generate_answer(
                gen_model,
                context,
                query,
                sources=articles,
                articles=articles,
                policy="warn",
                allow_regenerate=True
            )

            answer = result["answer"]
            report = result["verification"]

        # ---------------- UI ----------------
        st.subheader("📌 الإجابة القانونية")
        st.markdown(
            f"<div class='answer-box'>{answer}</div>",
            unsafe_allow_html=True
        )

        if report and not report["is_fully_supported"]:
            st.warning(
                f"⚠️ مواد غير مؤكدة: {report['unsupported_articles']} | "
                f"أرقام/عقوبات غير مؤكدة: {report['unsupported_numeric_claims']}"
            )