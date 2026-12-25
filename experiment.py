"""Chinese agent-memory recall: how should text be tokenized for BM25?

60 fictional Chinese memory entries, 30 paraphrased queries, one correct
entry each. Four tokenizers under identical BM25 (k1=1.5, b=0.75):
  whole  - whitespace/punctuation split (what English-first frameworks do;
           Chinese has no spaces, so a sentence becomes ~one token)
  char   - single characters
  bigram - character bigrams
  jieba  - jieba word segmentation
Metrics: Recall@1 / Recall@3 / MRR.
"""
import json
import math
import re
from collections import Counter

import jieba

jieba.setLogLevel(60)


def tok_whole(text: str) -> list[str]:
    return [t for t in re.split(r"[\s，。！？、；：,.!?;:]+", text) if t]


def tok_char(text: str) -> list[str]:
    return [c for c in text if c.isalnum()]


def tok_bigram(text: str) -> list[str]:
    chars = [c for c in text if c.isalnum()]
    return ["".join(chars[i:i + 2]) for i in range(len(chars) - 1)]


def tok_jieba(text: str) -> list[str]:
    return [t for t in jieba.cut(text) if t.strip() and t not in "，。！？、；："]


TOKENIZERS = {"whole": tok_whole, "char": tok_char, "bigram": tok_bigram, "jieba": tok_jieba}


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.avg_len = sum(len(d) for d in docs) / len(docs)
        df = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def rank(self, query_tokens: list[str]) -> list[int]:
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            score = 0.0
            for t in query_tokens:
                if t not in tf:
                    continue
                denom = tf[t] + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                score += self.idf.get(t, 0.0) * tf[t] * (self.k1 + 1) / denom
            scores.append(score)
        return sorted(range(len(scores)), key=lambda i: -scores[i])


def main():
    data = json.load(open("dataset.json"))
    memories, queries = data["memories"], data["queries"]
    report = {}
    for name, tok in TOKENIZERS.items():
        bm25 = BM25([tok(m) for m in memories])
        r1 = r3 = 0
        mrr = 0.0
        misses = []
        for q in queries:
            ranking = bm25.rank(tok(q["q"]))
            rank = ranking.index(q["answer"]) + 1
            r1 += rank == 1
            r3 += rank <= 3
            mrr += 1.0 / rank
            if rank > 1:
                misses.append({"query": q["q"], "answer": memories[q["answer"]],
                               "rank": rank, "top1": memories[ranking[0]]})
        n = len(queries)
        report[name] = {"recall@1": round(r1 / n, 3), "recall@3": round(r3 / n, 3),
                        "mrr": round(mrr / n, 3), "misses": misses}
        print(f"{name:7s} R@1={r1}/{n}  R@3={r3}/{n}  MRR={mrr/n:.3f}")
    json.dump(report, open("results.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
