"""v2: 360 memories / 100 queries. BM25 tokenizers vs vector vs RRF fusion.

Vector: BAAI/bge-small-zh-v1.5 via fastembed (ONNX, CPU).
Fusion: reciprocal rank fusion (k=60) of char-BM25 + vector, jieba + vector.
Metric: best rank among acceptable answers -> Recall@1/@3, MRR.
"""
import json

import numpy as np
from fastembed import TextEmbedding

from experiment import BM25, TOKENIZERS

data = json.load(open("dataset_large.json"))
memories, queries = data["memories"], data["queries"]


def evaluate(rankings: list[list[int]]) -> dict:
    r1 = r3 = 0
    mrr = 0.0
    for ranking, q in zip(rankings, queries):
        rank = min(ranking.index(a) + 1 for a in q["acceptable"])
        r1 += rank == 1
        r3 += rank <= 3
        mrr += 1.0 / rank
    n = len(queries)
    return {"recall@1": round(r1 / n, 3), "recall@3": round(r3 / n, 3), "mrr": round(mrr / n, 3)}


def rrf(rankings_a, rankings_b, k=60):
    fused = []
    for ra, rb in zip(rankings_a, rankings_b):
        score = {}
        for r in (ra, rb):
            for pos, doc in enumerate(r):
                score[doc] = score.get(doc, 0.0) + 1.0 / (k + pos + 1)
        fused.append(sorted(score, key=lambda d: -score[d]))
    return fused


def main():
    results, all_rankings = {}, {}
    for name, tok in TOKENIZERS.items():
        bm25 = BM25([tok(m) for m in memories])
        all_rankings[f"bm25-{name}"] = [bm25.rank(tok(q["q"])) for q in queries]

    model = TextEmbedding("BAAI/bge-small-zh-v1.5")
    doc_emb = np.array(list(model.embed(memories)))
    doc_emb /= np.linalg.norm(doc_emb, axis=1, keepdims=True)
    q_emb = np.array(list(model.embed([q["q"] for q in queries])))
    q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
    sims = q_emb @ doc_emb.T
    all_rankings["vector-bge-small-zh"] = [list(np.argsort(-s)) for s in sims]

    all_rankings["rrf-char+vector"] = rrf(all_rankings["bm25-char"], all_rankings["vector-bge-small-zh"])
    all_rankings["rrf-jieba+vector"] = rrf(all_rankings["bm25-jieba"], all_rankings["vector-bge-small-zh"])
    all_rankings["rrf-char+jieba"] = rrf(all_rankings["bm25-char"], all_rankings["bm25-jieba"])

    for name, rankings in all_rankings.items():
        results[name] = evaluate(rankings)
        print(f"{name:22s} R@1={results[name]['recall@1']:.3f} R@3={results[name]['recall@3']:.3f} MRR={results[name]['mrr']:.3f}")
    json.dump(results, open("results_v2.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
