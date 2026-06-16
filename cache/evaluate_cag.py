"""
Compares Baseline RAG (cache disabled) vs Hybrid RAG+CAG (cache enabled)
on: retrieval quality (Recall/Precision/Hit Rate/MRR/NDCG), latency,
and cache hit ratio.

To simulate realistic repeated/overlapping traffic (which is what CAG is
designed for), the benchmark is run in two passes:
  Pass 1 ("cold"): each question asked once, in original order.
  Pass 2 ("warm"): the SAME questions re-asked in shuffled order, plus a
                   set of paraphrased near-duplicates of a subset of
                   questions, simulating realistic repeat/overlap traffic.
"""

import json
import time
import random
import numpy as np

from rag import load_vector_db, load_embedding_model, retrieve_candidates
from cache import QueryCache, ArticleCache, CAGLayer
import rag as rag_module
from evaluation import (
    recall_at_k, precision_at_k, hit_rate_at_k, mrr, ndcg_at_k, article_match
)


def reset_cache():
    """Swap in fresh, empty cache objects (simulates a cold process restart)."""
    rag_module._query_cache = QueryCache(max_size=500, sim_threshold=0.93)
    rag_module._article_cache = ArticleCache(max_hot_articles=200, promote_every=50)
    rag_module._cag = CAGLayer(rag_module._query_cache, rag_module._article_cache)


def run_pass(benchmark, index, metadata, emb_model, use_cache, k=10):
    rows = []
    latencies = []

    for item in benchmark:
        if not item["expected_article_numbers"]:
            continue

        t0 = time.perf_counter()
        retrieved = retrieve_candidates(
            item["question"], index, metadata, emb_model,
            top_n=30, use_cache=use_cache
        )
        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)

        rows.append({
            "id": item["id"],
            "latency_s": elapsed,
            "recall@k": recall_at_k(retrieved, item["expected_article_numbers"], k),
            "precision@k": precision_at_k(retrieved, item["expected_article_numbers"], k),
            "hit_rate@k": hit_rate_at_k(retrieved, item["expected_article_numbers"], k),
            "mrr": mrr(retrieved, item["expected_article_numbers"]),
            "ndcg@k": ndcg_at_k(retrieved, item["expected_article_numbers"], k),
        })

    agg = {
        "mean_latency_ms": float(np.mean(latencies)) * 1000,
        "p95_latency_ms": float(np.percentile(latencies, 95)) * 1000,
    }
    for metric in ["recall@k", "precision@k", "hit_rate@k", "mrr", "ndcg@k"]:
        vals = [r[metric] for r in rows if r[metric] is not None]
        agg[metric] = float(np.mean(vals)) if vals else None

    return rows, agg


def make_paraphrase_traffic(benchmark, fraction=0.4, seed=42):
    """
    Build a 'warm' traffic set: re-ask `fraction` of benchmark questions
    verbatim (simulates repeat queries) interleaved with the full set
    shuffled, to simulate realistic overlap without needing an LLM to
    generate paraphrases.
    """
    random.seed(seed)
    repeats = random.sample(benchmark, int(len(benchmark) * fraction))
    warm_set = benchmark + repeats
    random.shuffle(warm_set)
    return warm_set

def run_pass_with_generation(benchmark, index, metadata, emb_model, gen_model, use_cache, k=10):
    from rag import filter_by_intent, group_by_article, build_legal_context, generate_answer, infer_intent
    rows = []
    for item in benchmark:
        t0 = time.perf_counter()
        intents = infer_intent(item["question"])
        retrieved = retrieve_candidates(item["question"], index, metadata, emb_model,
                                         top_n=30, use_cache=use_cache)
        filtered = filter_by_intent(retrieved, intents)
        articles = group_by_article(filtered)
        context = build_legal_context(articles)
        result = generate_answer(gen_model, context, item["question"], articles, articles=articles)
        total_elapsed = time.perf_counter() - t0
        rows.append({"id": item["id"], "total_latency_s": total_elapsed})
    return rows

def main():
    with open("egyptian_criminal_law_benchmark.json", encoding="utf-8") as f:
        benchmark = json.load(f)

    index, metadata = load_vector_db()
    emb_model = load_embedding_model()

    results = {}

    # ---- Experiment A: Baseline RAG (cache OFF), cold traffic ----
    reset_cache()
    rows_a, agg_a = run_pass(benchmark, index, metadata, emb_model, use_cache=False)
    results["baseline_cold"] = agg_a

    # ---- Experiment B: Hybrid RAG+CAG, cold traffic (first pass, cache fills up) ----
    reset_cache()
    rows_b1, agg_b1 = run_pass(benchmark, index, metadata, emb_model, use_cache=True)
    results["hybrid_cold_first_pass"] = agg_b1
    results["hybrid_cold_first_pass_cache_stats"] = rag_module._query_cache.stats()

    # ---- Experiment C: Hybrid RAG+CAG, warm traffic (cache already populated,
    #      repeats + shuffled overlap) ----
    warm_traffic = make_paraphrase_traffic(benchmark, fraction=0.4)
    rows_c, agg_c = run_pass(warm_traffic, index, metadata, emb_model, use_cache=True)
    results["hybrid_warm"] = agg_c
    results["hybrid_warm_cache_stats"] = rag_module._query_cache.stats()
    results["hybrid_warm_article_cache_stats"] = rag_module._article_cache.stats()

    # ---- Experiment D: Baseline RAG, same warm traffic (cache OFF, for fair
    #      latency comparison under identical query load) ----
    reset_cache()
    rows_d, agg_d = run_pass(warm_traffic, index, metadata, emb_model, use_cache=False)
    results["baseline_warm"] = agg_d

    print(json.dumps(results, ensure_ascii=False, indent=2))

    with open("cag_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "baseline_cold": {"rows": rows_a, "agg": agg_a},
            "hybrid_cold_first_pass": {"rows": rows_b1, "agg": agg_b1},
            "hybrid_warm": {"rows": rows_c, "agg": agg_c},
            "baseline_warm": {"rows": rows_d, "agg": agg_d},
            "summary": results,
        }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()