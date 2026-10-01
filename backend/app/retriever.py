"""Small dependency-free BM25 retriever over car descriptions + FAQ docs.

This is the "R" in RAG for the project. It is intentionally lexical so the
demo runs offline with no embedding model; `Retriever` can be swapped for an
embedding/vector-store backend without touching callers.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache

from .catalog import DATA_DIR, load_cars

STOP = set("a an the is are was were do does did of to in on for and or it its i you we my me can what how which "
           "with about this that have has be at as by from your our any there than then so if".split())


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks if t not in STOP]


class Retriever:
    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokenize(d["title"] + " " + d["text"])) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 0
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = tokenize(query)
        scored = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s > 0:
                scored.append({**self.docs[i], "score": round(s, 3)})
        return sorted(scored, key=lambda d: -d["score"])[:k]


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    docs = [{"id": c["id"], "title": c["name"], "kind": "car",
             "text": f"{c['type']} {c['fuel']} ${c['price']} {c['seats']} seats {c['cargo_cu_ft']} cu ft cargo "
                     f"{' '.join(c['usage'])}. {c['description']}"} for c in load_cars()]
    with open(DATA_DIR / "faq.json", encoding="utf-8") as f:
        docs += [{**d, "kind": "faq"} for d in json.load(f)]
    return Retriever(docs)
