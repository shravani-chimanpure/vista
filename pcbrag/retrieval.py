"""Hybrid retrieval: BM25 (keyword) + LSA (semantic) fused with reciprocal rank fusion."""
import math
import re
from collections import Counter
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from .config import RRF_K, TOP_K
from .schemas import Hit

_STOP = set("a an the of and or to in on at is are be by for with from as it this that".split())


def tokenize(text):
    toks = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in toks]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query):
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return np.array(out)


class DenseLSA:
    """Lightweight semantic backend (TF-IDF + truncated SVD). Swap for a sentence-embedding
    model by implementing the same scores(query) interface."""
    def __init__(self, docs, dims=48):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, tokenizer=tokenize,
                                   lowercase=False, token_pattern=None)
        X = self.vec.fit_transform(docs)
        k = max(2, min(dims, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        self.D = self._norm(self.svd.fit_transform(X))

    @staticmethod
    def _norm(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1
        return M / n

    def scores(self, query):
        q = self._norm(self.svd.transform(self.vec.transform([query])))
        return (self.D @ q.T).ravel()


class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        texts = [c.index_text for c in chunks]
        self.bm25 = BM25(texts)
        self.dense = DenseLSA(texts)

    def search(self, query, k=TOP_K):
        b = self.bm25.scores(query)
        d = self.dense.scores(query)
        rrf = np.zeros(len(self.chunks))
        for scores, valid in ((b, b > 0), (d, np.ones(len(d), bool))):
            order = [i for i in np.argsort(-scores) if valid[i]]
            for r, i in enumerate(order):
                rrf[i] += 1.0 / (RRF_K + r + 1)
        top = np.argsort(-rrf)[:k]
        return [Hit(self.chunks[i], float(b[i]), float(d[i]), float(rrf[i]), r + 1)
                for r, i in enumerate(top) if rrf[i] > 0]
