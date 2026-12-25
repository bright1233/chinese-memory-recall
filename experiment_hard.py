"""Hard queries: synonym paraphrases that avoid the memory's exact words.

Each query targets one (fact_type, value) combo from dataset_large but
phrases it with synonyms / hypernyms / descriptions, so lexical overlap
is low -- the realistic case for agent memory recall ("我对象在哪上班"
style). Same methods as v2.
"""
import json

import numpy as np
from fastembed import TextEmbedding

from experiment import BM25, TOKENIZERS
from experiment_v2 import evaluate, rrf
from make_dataset import FACTS

# (query, fact_type_index, value) -- query avoids the value's characters where possible
HARD = [
    ("谁喜欢投篮", 0, "打篮球"), ("谁爱踢球", 0, "踢足球"), ("谁打羽球", 0, "打羽毛球"),
    ("谁爱下水扑腾", 0, "游泳"), ("谁喜欢登山", 0, "爬山"), ("谁爱骑单车", 0, "骑行"),
    ("谁不能碰坚果", 1, "花生"), ("谁吃不了水产", 1, "海鲜"), ("谁对热带水果过敏", 1, "芒果"),
    ("谁家里有只猫主子", 2, "橘猫"), ("谁养了短腿狗", 2, "柯基"), ("谁养了大金毛犬", 2, "金毛"),
    ("谁在金融机构上班", 3, "银行"), ("谁在医疗机构工作", 3, "医院"), ("谁是老师", 3, "学校"),
    ("谁老家在湘", 4, "湖南"), ("谁是川妹子那边的", 4, "四川"), ("谁来自彩云之南", 4, "云南"),
    ("谁清晨去晨练跑步", 5, "跑步五公里"), ("谁早上练太极拳", 5, "打太极"), ("谁晨起遛弯带狗", 5, "遛狗"),
    ("谁吃饭不要芫荽", 6, "香菜"), ("谁一点辣都沾不得", 6, "辣椒"), ("谁不吃五花肉", 6, "肥肉"),
    ("谁在考律师证", 7, "司法考试"), ("谁在考研", 7, "研究生考试"), ("谁在考CPA", 7, "注册会计师"),
    ("谁爱喝美式", 9, "冰美式"), ("谁爱品龙井那类", 9, "绿茶"), ("谁早上喝黄豆浆", 9, "豆浆"),
    ("谁爱看宇宙题材的片子", 13, "科幻"), ("谁喜欢烧脑片", 13, "悬疑"), ("谁爱看搞笑片", 13, "喜剧"),
    ("谁在练钢琴", 14, "钢琴"), ("谁在学东瀛语言", 14, "日语"), ("谁在学写代码", 14, "编程"),
    ("谁开了面馆", 16, "牛肉面"), ("谁卖鲜花", 16, "花"), ("谁开饮品店卖珍珠奶茶", 16, "奶茶"),
    ("谁收藏老邮票", 18, "邮票"), ("谁爱买限量球鞋收藏", 18, "球鞋"), ("谁收藏黑胶", 18, "黑胶唱片"),
]

data = json.load(open("dataset_large.json"))
memories = data["memories"]
# rebuild (type,value) per memory by matching templates
entries = []
for m in memories:
    for ti, (tmpl, _, values) in enumerate(FACTS):
        hit = [v for v in values if tmpl.format(n="XX", v=v)[2:] == m[2:]]
        if hit:
            entries.append((ti, hit[0])); break
    else:
        entries.append((-1, ""))

queries = [{"q": q, "acceptable": [i for i, e in enumerate(entries) if e == (ti, v)]}
           for q, ti, v in HARD]
assert all(q["acceptable"] for q in queries), [q for q in queries if not q["acceptable"]]

import experiment_v2
experiment_v2.queries = queries  # evaluate() reads module-level queries

rankings = {}
for name, tok in TOKENIZERS.items():
    bm25 = BM25([tok(m) for m in memories])
    rankings[f"bm25-{name}"] = [bm25.rank(tok(q["q"])) for q in queries]

model = TextEmbedding("BAAI/bge-small-zh-v1.5")
doc_emb = np.array(list(model.embed(memories))); doc_emb /= np.linalg.norm(doc_emb, axis=1, keepdims=True)
q_emb = np.array(list(model.embed([q["q"] for q in queries]))); q_emb /= np.linalg.norm(q_emb, axis=1, keepdims=True)
rankings["vector-bge-small-zh"] = [list(np.argsort(-s)) for s in q_emb @ doc_emb.T]
rankings["rrf-char+vector"] = rrf(rankings["bm25-char"], rankings["vector-bge-small-zh"])
rankings["rrf-jieba+vector"] = rrf(rankings["bm25-jieba"], rankings["vector-bge-small-zh"])

results = {}
for name, r in rankings.items():
    results[name] = experiment_v2.evaluate(r)
    print(f"{name:22s} R@1={results[name]['recall@1']:.3f} R@3={results[name]['recall@3']:.3f} MRR={results[name]['mrr']:.3f}")
json.dump(results, open("results_hard.json", "w"), ensure_ascii=False, indent=2)
