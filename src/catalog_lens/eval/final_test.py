"""FINAL held-out TEST evaluation. Run ONCE: python -m catalog_lens.eval.final_test

Every model is rebuilt with the configuration chosen on VAL (or loaded from its saved checkpoint) and scored on
TEST. Writes results/final_test.json, results/final_test_table.md and *_test.json/*_cm.png per model.
"""
import json

import numpy as np
import pandas as pd
import torch

from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.embeddings.store import load_embeddings
from catalog_lens.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from catalog_lens.eval.metrics import macro_f1, save_eval

NAMES = {
    "majority": "Majority class", "tfidf": "TF-IDF + LogReg (title)", "lgbm": "LightGBM (tabular attributes)",
    "probe_image": "CLIP image linear probe", "probe_text": "CLIP text linear probe",
    "cnn": "Fine-tuned ResNet-18 (image)", "fusion_img_txt": "Fusion MLP: CLIP image + text",
    "fusion_img_txt_tab": "Fusion MLP: CLIP image + text + tabular",
}


def rj(res, name):
    return json.loads((res / f"{name}.json").read_text())


def predict_all(cfg, splits, labels):
    from sklearn.linear_model import LogisticRegression

    from catalog_lens.baselines import text_tfidf
    res, art, t, seed = cfg["paths"]["results"], cfg["paths"]["artifacts"], cfg["target"], cfg["seed"]
    tr, te = splits["train"], splits["test"]
    lab, lab2id = np.array(labels), {l: i for i, l in enumerate(labels)}
    P = {"majority": np.array([tr[t].mode()[0]] * len(te), dtype=object)}

    P["tfidf"] = text_tfidf.build(rj(res, "tfidf_val")["best_C"], seed).fit(tr["title"], tr[t]).predict(te["title"])

    # LightGBM runs in a subprocess (OpenMP clash with torch on macOS; see DECISIONS.md)
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "catalog_lens.baselines.tabular_lgbm", "--test"], check=True)
    P["lgbm"] = np.load(res / "preds" / "lgbm_test_raw.npy", allow_pickle=True)

    for kind in ("image", "text"):
        Xtr, ids_tr = load_embeddings("train", kind, cfg)
        Xte, ids_te = load_embeddings("test", kind, cfg)
        assert (ids_tr == tr["id"].values).all() and (ids_te == te["id"].values).all()
        C = rj(res, f"probe_{kind}_val")["best_C"]
        P[f"probe_{kind}"] = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed).fit(
            Xtr, tr[t]).predict(Xte)

    from torch.utils.data import DataLoader

    from catalog_lens.models.finetune_cnn import ProductImages, build_model, build_transforms
    from catalog_lens.utils import get_device
    device = get_device()
    ck = torch.load(art / "cnn_best.pt", map_location=device)
    cnn = build_model(ck["model"], len(labels), pretrained=False).to(device)
    cnn.load_state_dict(ck["state_dict"])
    cnn.eval()
    dl = DataLoader(ProductImages(te, labels, build_transforms(ck["image_size"])[1], t), 256)
    with torch.no_grad():
        P["cnn"] = lab[np.concatenate([cnn(x.to(device)).argmax(1).cpu().numpy() for x, _ in dl])]

    from catalog_lens.models.fusion_mlp import FusionMLP, TabularEncoder, build_features
    for name in ("fusion_img_txt", "fusion_img_txt_tab"):
        ck = torch.load(art / f"{name}.pt")
        enc = TabularEncoder()
        enc.vocab = ck["tab_vocab"]
        m = FusionMLP(ck["in_dim"], len(labels))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        X = build_features("test", te, cfg, tab_enc=enc, **ck["flags"])
        with torch.no_grad():
            proba = torch.softmax(m(torch.from_numpy(X)), 1).numpy()
        P[name] = lab[proba.argmax(1)]
        if name == "fusion_img_txt":
            np.save(art / "fusion_img_txt_test_proba.npy", proba)
    return P


def twin_mask(cfg, thresh=0.98) -> np.ndarray:
    """True for test items whose image has a near-identical twin (cosine > thresh) in train."""
    Xtr, _ = load_embeddings("train", "image", cfg)
    Xte, _ = load_embeddings("test", "image", cfg)
    best = np.concatenate([(Xte[i:i + 1000] @ Xtr.T).max(1) for i in range(0, len(Xte), 1000)])
    return best > thresh


def llm_on_test(cfg, splits, labels, fusion_pred):
    from dotenv import load_dotenv

    from catalog_lens.config import ROOT
    from catalog_lens.llm import extract as L
    load_dotenv(ROOT / ".env")
    import anthropic
    from concurrent.futures import ThreadPoolExecutor
    t, art = cfg["target"], cfg["paths"]["artifacts"]
    tr, te = splits["train"], splits["test"].reset_index(drop=True)
    ls = L.label_sets(tr)
    sample = L.stratified_sample(te, t, cfg["llm"]["sample_size"], cfg["llm"]["min_per_class"], cfg["seed"])
    ext = L.Extractor(anthropic.Anthropic(max_retries=6), cfg, ls, L.Cache(art / "llm_cache_test.jsonl"),
                      L.few_shot_examples(tr, t, cfg["seed"]), "few_shot_test")
    with ThreadPoolExecutor(cfg["llm"]["max_workers"]) as pool:
        recs = list(pool.map(lambda r: ext.extract(r.id, r.title), sample.itertuples()))
    summ = L.summarize(recs, sample, ls, cfg)
    y = sample[t].values
    p_llm = np.array([(r.get("parsed") or {}).get(t, "__invalid__") for r in recs], dtype=object)
    p_fus = fusion_pred[sample.index.values]
    f = lambda a, b: macro_f1(a, b, labels)
    out = {"n": len(sample), "llm_summary": summ}
    for name, p in (("claude_few_shot", p_llm), ("fusion_img_txt", p_fus)):
        point, lo, hi = bootstrap_ci(y, p, f, seed=cfg["seed"])
        out[name] = {"macro_f1_usage": point, "ci95": [lo, hi], "accuracy": float((p == y).mean())}
    out["fusion_minus_claude"] = dict(zip(["diff", "low", "high", "p_not_better"],
                                          paired_bootstrap_diff(y, p_fus, p_llm, f, seed=cfg["seed"])))
    return out


def main():
    cfg = load_config()
    res, t, seed = cfg["paths"]["results"], cfg["target"], cfg["seed"]
    splits, labels = load_splits(cfg)
    te = splits["test"]
    y = te[t].values
    f = lambda a, b: macro_f1(a, b, labels)
    P = predict_all(cfg, splits, labels)
    twins = twin_mask(cfg)
    final = {"split": "test", "n": len(te), "n_twin_free": int((~twins).sum()), "models": {}}
    for k, p in P.items():
        m = save_eval(f"{k}_test", y, p, labels, res, {"model": k})
        point, lo, hi = bootstrap_ci(y, p, f, seed=seed)
        tf_point, tf_lo, tf_hi = bootstrap_ci(y[~twins], p[~twins], f, seed=seed)
        final["models"][k] = {"name": NAMES[k], "macro_f1": point, "ci95": [lo, hi], "accuracy": m["accuracy"],
                              "per_class_f1": {c: v["f1"] for c, v in m["per_class"].items()},
                              "twin_free_macro_f1": tf_point, "twin_free_ci95": [tf_lo, tf_hi]}
        print(f"{k:<20} macro-F1={point:.4f} [{lo:.4f}, {hi:.4f}] acc={m['accuracy']:.4f} twin-free={tf_point:.4f}")
    best = max(final["models"], key=lambda k: final["models"][k]["macro_f1"])
    final["best_model"] = best
    final["best_minus_tfidf"] = dict(zip(["diff", "low", "high", "p_not_better"],
                                         paired_bootstrap_diff(y, P[best], P["tfidf"], f, seed=seed)))
    final["chosen_on_val"] = "fusion_img_txt"
    final["chosen_minus_tfidf"] = dict(zip(["diff", "low", "high", "p_not_better"],
                                           paired_bootstrap_diff(y, P["fusion_img_txt"], P["tfidf"], f, seed=seed)))
    final["llm_vs_trained_test"] = llm_on_test(cfg, splits, labels, P["fusion_img_txt"])
    (res / "final_test.json").write_text(json.dumps(final, indent=2, default=float))
    print("best:", best, "| chosen-on-val minus tfidf:", final["chosen_minus_tfidf"])
    print("LLM on test:", json.dumps({k: v for k, v in final["llm_vs_trained_test"].items() if k != "llm_summary"}))


if __name__ == "__main__":
    main()
