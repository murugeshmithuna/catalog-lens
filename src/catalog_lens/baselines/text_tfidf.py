"""TF-IDF on titles + balanced logistic regression. Run: python -m catalog_lens.baselines.text_tfidf"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.metrics import macro_f1, save_eval


def build(C: float, seed: int):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2),
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed),
    )


def main():
    cfg = load_config()
    splits, labels = load_splits(cfg)
    t = cfg["target"]
    tr, va = splits["train"], splits["val"]
    sweep = {}
    for C in [0.1, 1, 10]:
        model = build(C, cfg["seed"]).fit(tr["title"], tr[t])
        sweep[C] = macro_f1(va[t], model.predict(va["title"]), labels)
        print(f"C={C}: val macro-F1={sweep[C]:.4f}")
    best_C = max(sweep, key=sweep.get)
    model = build(best_C, cfg["seed"]).fit(tr["title"], tr[t])
    m = save_eval("tfidf_val", va[t].values, model.predict(va["title"]), labels, cfg["paths"]["results"],
                  {"model": "tfidf_logreg", "best_C": best_C, "C_sweep": {str(k): v for k, v in sweep.items()}})
    print(f"tfidf best C={best_C}: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")
    return m


if __name__ == "__main__":
    main()
