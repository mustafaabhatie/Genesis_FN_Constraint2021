"""Feature-block ablation on the official CONSTRAINT 2021 split.
Every combination of s (statistics), w (word n-grams) and c (character n-grams) is a linear SVM
with equal block weights. C is chosen on the validation split, the model is refitted on
train + validation, and the test split is scored once. P-values: exact McNemar test against all three blocks."""
import os, re
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

CS = [0.03, 0.1, 0.3, 1, 3, 10, 30]
COMBOS = ["s", "w", "c", "ws", "cs", "wc", "wcs"]

def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"http\S+", " URL ", str(t))).strip().lower()

def stats(d):
    return np.array([[len(t), len(t.split()), "http" in t, t.count("#"),
                      sum(c.isdigit() for c in t) / max(1, len(t)), sum(c.isupper() for c in t) / max(1, len(t)),
                      t.count("!"), t.count("?"), t.count("@")] for t in d.tweet], float)

def build(fit_d, other):
    text = lambda d: [norm(t) for t in d.tweet]
    vw = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=200000).fit(text(fit_d))
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=3, sublinear_tf=True, max_features=300000).fit(text(fit_d))
    sc = StandardScaler().fit(stats(fit_d))
    f = lambda d: {"w": vw.transform(text(d)), "c": vc.transform(text(d)), "s": csr_matrix(sc.transform(stats(d)) / 3)}
    return f(fit_d), f(other)

def stack(D, blocks):
    return hstack([D[k] for k in blocks]).tocsr()

def scores(X, y, Z, C):
    return LinearSVC(C=C, max_iter=200000, random_state=0).fit(X, y).decision_function(Z)

def main():
    tr, va, te = [pd.read_csv(f"data/constraint_{s}.csv") for s in ("train", "val", "test")]
    ytr, yva, yte = [(d.label == "fake").astype(int).values for d in (tr, va, te)]
    A, B = build(tr, va)
    A2, B2 = build(pd.concat([tr, va]), te)
    y2 = np.r_[ytr, yva]
    def val(b, C):
        return b, C, f1_score(yva, scores(stack(A, b), ytr, stack(B, b), C) > 0, average="macro")
    vals = Parallel(n_jobs=-1, max_nbytes=None)(delayed(val)(b, C) for b in COMBOS for C in CS)
    wrong, rows = {}, []
    for b in COMBOS:
        v, C = max((x[2], x[1]) for x in vals if x[0] == b)
        s = scores(stack(A2, b), y2, stack(B2, b), C)
        p = (s > 0).astype(int)
        wrong[b] = p != yte
        rows.append(dict(blocks=b, C=C, val_f1=v, acc=accuracy_score(yte, p), f1=f1_score(yte, p, average="macro"),
                         auc=roc_auc_score(yte, s), errors=int(wrong[b].sum())))
    for r in rows:
        x = int((wrong["wcs"] & ~wrong[r["blocks"]]).sum()); y = int((~wrong["wcs"] & wrong[r["blocks"]]).sum())
        r.update(only_full_wrong=x, only_this_wrong=y, p=binomtest(min(x, y), x + y).pvalue if x + y else 1.0)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/ablation.csv", index=False)
    print(df.round(4).to_string(index=False))

if __name__ == "__main__":
    main()
