import json
from rag import load_vector_db, load_embedding_model, load_generation_model
from evaluation import evaluate_retrieval, evaluate_generation

with open("egyptian_criminal_law_benchmark.json", encoding="utf-8") as f:
    benchmark = json.load(f)

index, metadata = load_vector_db()
emb_model = load_embedding_model()
gen_model = load_generation_model("gemma3:4b")

retrieval_rows, retrieval_agg = evaluate_retrieval(benchmark, index, metadata, emb_model, k=10)
print("Retrieval metrics:", retrieval_agg)

gen_rows, gen_agg = evaluate_generation(benchmark, index, metadata, emb_model, gen_model)
print("Generation metrics:", gen_agg)

with open("evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump({"retrieval": retrieval_rows, "generation": gen_rows,
               "retrieval_agg": retrieval_agg, "generation_agg": gen_agg},
              f, ensure_ascii=False, indent=2)