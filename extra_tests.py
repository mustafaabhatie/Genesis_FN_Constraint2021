"""Extra comparisons on the official CONSTRAINT 2021 split (same features and splits as genesis_fn.py).
1. Random search over the five values tuned by the genetic algorithm, with 384 candidates per seed
   (population 24 x 16 evaluated populations = the evaluations of one genetic algorithm run).
2. SVM with an RBF kernel and equal block weights; C and gamma are chosen on the validation split.
3. Prediction time per post.
Settings are chosen on validation macro-F1, the model is refitted on train + validation, and the test split is scored once.
QUICK=1 runs a short check only."""
import os, re, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

QUICK = os.environ.get("QUICK") == "1"
N, SEEDS = (3, [0]) if QUICK else (384, [0, 1, 2])
CS, GAMMAS = ([10], [0.1]) if QUICK else ([1, 3, 10, 30, 100], [0.03, 0.1, 0.3, 1.0])
LO, HI = np.array([0, 0, 0, -1.5, -0.5]), np.array([3, 3, 3, 2, 0.5])

def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"http\S+", " URL ", str(t))).strip().lower()

def stats(d):
    return np.array([[len(t), len(t.split()), "http" in t, t.count("#"),
                      sum(c.isdigit() for c in t) / max(1, len(t)), sum(c.isupper() for c in t) / max(1, len(t)),
                      t.count("!"), t.count("?"), t.count("@")] for t in d.tweet], float)

def features(fit_d):
    text = lambda d: [norm(t) for t in d.tweet]
    vw = TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=200000).fit(text(fit_d))
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=3, sublinear_tf=True, max_features=300000).fit(text(fit_d))
    sc = StandardScaler().fit(stats(fit_d))
    return lambda d: [vw.transform(text(d)), vc.transform(text(d)), csr_matrix(sc.transform(stats(d)) / 3)]

def stack(blocks, w):
    return hstack([b * x for b, x in zip(blocks, w)]).tocsr()

def linear(c, X, y, Z):
    m = LinearSVC(C=10 ** c[3], max_iter=5000).fit(stack(X, c[:3]), y)
    return m, m.decision_function(stack(Z, c[:3])) - c[4]

def row(name, y, s, **extra):
    p = (s > 0).astype(int)
    return dict(method=name, acc=accuracy_score(y, p), prec=precision_score(y, p), rec=recall_score(y, p),
                f1_macro=f1_score(y, p, average="macro"), auc=roc_auc_score(y, s), errors=int((p != y).sum()), **extra)

def main():
    tr, va, te = [pd.read_csv(f"data/constraint_{s}.csv") for s in ("train", "val", "test")]
    ytr, yva, yte = [(d.label == "fake").astype(int).values for d in (tr, va, te)]
    f1 = features(tr); A, B = f1(tr), f1(va)
    tv = pd.concat([tr, va]); y2 = np.r_[ytr, yva]
    f2 = features(tv); A2, B2 = f2(tv), f2(te)
    macro = lambda s: f1_score(yva, s > 0, average="macro")
    rows = []
    for sd in SEEDS:
        rng = np.random.default_rng(1000 + sd)
        P = [LO + (HI - LO) * rng.random(5) for _ in range(N)]
        v = Parallel(n_jobs=-1, max_nbytes=None)(delayed(lambda c: macro(linear(c, A, ytr, B)[1]))(c) for c in P)
        best = P[int(np.argmax(v))]
        m, s = linear(best, A2, y2, B2)
        rows.append(row(f"random search, seed {sd}", yte, s, val_f1=max(v), C=10 ** best[3]))
    t = time.time(); m.decision_function(stack(f2(te), best[:3])); print(f"prediction: {1000 * (time.time() - t) / len(te):.2f} ms per post")
    one = np.ones(3); X, Z = stack(A, one), stack(B, one)
    v, C, g = max((macro(SVC(C=C, gamma=g, cache_size=500).fit(X, ytr).decision_function(Z)), C, g) for C in CS for g in GAMMAS)
    s = SVC(C=C, gamma=g, cache_size=500).fit(stack(A2, one), y2).decision_function(stack(B2, one))
    rows.append(row("RBF SVM", yte, s, val_f1=v, C=C, gamma=g))
    os.makedirs("results", exist_ok=True)
    out = "results/extra_tests_quick.csv" if QUICK else "results/extra_tests.csv"
    pd.DataFrame(rows).to_csv(out, index=False); print(pd.DataFrame(rows).round(4).to_string(index=False))

if __name__ == "__main__":
    main()
