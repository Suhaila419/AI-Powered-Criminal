import numpy as np
from rag import group_by_article,retrieve_candidates, infer_intent, filter_by_intent
from verification import normalize_digits
from sentence_transformers import util
from verification import verify_answer

def article_match(retrieved_meta, expected_article_numbers):
    """True if a retrieved chunk's article_number is in the expected set."""
    art_num = normalize_digits(str(retrieved_meta.get("article_number", "")))
    expected = {normalize_digits(str(a)) for a in expected_article_numbers}
    return art_num in expected


def recall_at_k(retrieved, expected_articles, k):
    top_k = retrieved[:k]
    found = {
        normalize_digits(str(r.get("article_number", "")))
        for r in top_k
        if article_match(r, expected_articles)
    }
    expected = {normalize_digits(str(a)) for a in expected_articles}
    if not expected:
        return None  # not applicable (e.g., definition questions w/o specific article)
    return len(found & expected) / len(expected)

def precision_at_k(retrieved, expected_articles, k):
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    relevant = sum(1 for r in top_k if article_match(r, expected_articles))
    return relevant / len(top_k)

def precision_at_relevant_count(retrieved, expected_articles, k_cap=None):
    """
    Precision computed over min(k_cap, max(len(expected), 1)) instead of
    a fixed k=10. This avoids penalizing single-answer questions with an
    artificial ceiling, while still working for multi-article questions
    (q119, q120 in your benchmark).
    """
    n_expected = max(len(expected_articles), 1)
    window = retrieved[:n_expected] if k_cap is None else retrieved[:min(n_expected, k_cap)]
    if not window:
        return 0.0
    relevant = sum(1 for r in window if article_match(r, expected_articles))
    return relevant / len(window)

def hit_rate_at_k(retrieved, expected_articles, k):
    top_k = retrieved[:k]
    return 1.0 if any(article_match(r, expected_articles) for r in top_k) else 0.0


def mrr(retrieved, expected_articles):
    for i, r in enumerate(retrieved, start=1):
        if article_match(r, expected_articles):
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved, expected_articles, k):
    top_k = retrieved[:k]
    dcg = 0.0
    for i, r in enumerate(top_k, start=1):
        rel = 1.0 if article_match(r, expected_articles) else 0.0
        dcg += rel / np.log2(i + 1)
    ideal_hits = min(len(expected_articles), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(benchmark, index, metadata, emb_model, k=10):
    rows = []
    for item in benchmark:
        if not item["expected_article_numbers"]:
            continue  # skip questions with no specific article (e.g. pure definitions)
        intent = infer_intent(item["question"])

        retrieved = retrieve_candidates(
            item["question"],
            index,
            metadata,
            emb_model,
            top_n=10
        )

        retrieved = filter_by_intent(retrieved, intent)

        retrieved = group_by_article(retrieved)
        rows.append({
            "id": item["id"],
            "recall@k": recall_at_k(retrieved, item["expected_article_numbers"], k),
            #"precision@k": precision_at_k(retrieved, item["expected_article_numbers"], k),
            "precision@relevant":
                    precision_at_relevant_count(
                        retrieved,
                        item["expected_article_numbers"]
                    ),
            "hit_rate@k": hit_rate_at_k(retrieved, item["expected_article_numbers"], k),
            "mrr": mrr(retrieved, item["expected_article_numbers"]),
            "ndcg@k": ndcg_at_k(retrieved, item["expected_article_numbers"], k),
        })

    aggregate = {
        metric: float(np.mean([r[metric] for r in rows if r[metric] is not None]))
        for metric in ["recall@k","precision@relevant", "hit_rate@k", "mrr", "ndcg@k"]
    }
    return rows, aggregate





def answer_relevancy(question, answer, emb_model):
    """Cosine similarity between question and answer embeddings."""
    q_emb = emb_model.encode(question, convert_to_numpy=True, normalize_embeddings=True)
    a_emb = emb_model.encode(answer, convert_to_numpy=True, normalize_embeddings=True)
    return float(util.cos_sim(q_emb, a_emb))


def context_precision(retrieved_articles, expected_article_numbers):
    """Fraction of retrieved/used articles that are actually relevant."""
    if not retrieved_articles:
        return 0.0
    relevant = sum(
        1 for a in retrieved_articles
        if normalize_digits(str(a.get("article_number", ""))) in
           {normalize_digits(str(e)) for e in expected_article_numbers}
    )
    return relevant / len(retrieved_articles)

def context_precision_relevant(
    retrieved_articles,
    expected_article_numbers,
    k_cap=None
):
    """
    Precision computed over the first N retrieved articles,
    where N = number of expected articles.
    """

    n_expected = max(len(expected_article_numbers), 1)

    if k_cap is None:
        window = retrieved_articles[:n_expected]
    else:
        window = retrieved_articles[:min(n_expected, k_cap)]

    if not window:
        return 0.0

    expected = {
        normalize_digits(str(e))
        for e in expected_article_numbers
    }

    relevant = sum(
        1
        for a in window
        if normalize_digits(
            str(a.get("article_number", ""))
        ) in expected
    )

    return relevant / len(window)

def context_recall(retrieved_articles, expected_article_numbers):
    if not expected_article_numbers:
        return None
    retrieved_nums = {
        normalize_digits(str(a.get("article_number", ""))) for a in retrieved_articles
    }
    expected = {normalize_digits(str(e)) for e in expected_article_numbers}
    return len(retrieved_nums & expected) / len(expected)


def faithfulness(answer, articles):
    """Reuse Phase 1 verification — fraction of claims that ARE supported."""
    report = verify_answer(answer, articles)
    return report["support_ratio"]


def hallucination_rate(results):
    """Fraction of answers in `results` that have unsupported claims."""
    flagged = sum(1 for r in results if not r["verification"]["is_fully_supported"])
    return flagged / len(results) if results else 0.0


def evaluate_generation(benchmark, index, metadata, emb_model, gen_model):
    from rag import retrieve_candidates, filter_by_intent, group_by_article, build_legal_context, infer_intent
    from rag import generate_answer  # the Phase 1-modified version

    rows = []
    for item in benchmark:
        intents = infer_intent(item["question"])
        candidates = retrieve_candidates(item["question"], index, metadata, emb_model)
        filtered = filter_by_intent(candidates, intents)
        articles = group_by_article(filtered)
        context = build_legal_context(articles)

        result = generate_answer(gen_model, context, item["question"], articles,
                                  articles=articles, policy="warn", allow_regenerate=True)

        rows.append({
            "id": item["id"],
            "answer": result["answer"],
            "verification": result["verification"],
            "answer_relevancy": answer_relevancy(item["question"], result["answer"], emb_model),
            # "context_precision":
            #                 context_precision(
            #                     articles,
            #                     item["expected_article_numbers"]
            #                 ),

            "context_precision_relevant":
                    context_precision_relevant(
                        articles,
                        item["expected_article_numbers"]
                    ),
            "context_recall": context_recall(articles, item["expected_article_numbers"]),
            "faithfulness": faithfulness(result["answer"], articles),
        })

    aggregate = {
        "answer_relevancy": float(np.mean([r["answer_relevancy"] for r in rows])),
        # "context_precision": float(np.mean([r["context_precision"] for r in rows])),
        "context_precision_relevant":float(np.mean([r["context_precision_relevant"]for r in rows])),
        "context_recall": float(np.mean([r["context_recall"] for r in rows if r["context_recall"] is not None])),
        "faithfulness": float(np.mean([r["faithfulness"] for r in rows])),
        "hallucination_rate": hallucination_rate(rows),
    }
    return rows, aggregate