"""Majority-class baseline. Run: python -m catalog_lens.baselines.majority"""
from catalog_lens.config import load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.metrics import save_eval


def main():
    cfg = load_config()
    splits, labels = load_splits(cfg)
    t = cfg["target"]
    majority = splits["train"][t].mode()[0]
    y_val = splits["val"][t].values
    m = save_eval("majority_val", y_val, [majority] * len(y_val), labels, cfg["paths"]["results"],
                  {"model": "majority", "predicts": majority})
    print(f"majority ({majority}): acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")
    return m


if __name__ == "__main__":
    main()
