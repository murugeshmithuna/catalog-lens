"""Error analysis sheet for the best model. Run: python -m catalog_lens.eval.error_sheet

Writes results/error_sheet.csv (50 most-confident wrong + 50 random wrong val predictions),
results/error_grid*.png and prints the top confused class pairs. Tags are filled in afterwards.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from catalog_lens.config import ROOT, load_config
from catalog_lens.data.load import load_splits

CAUSE_TAGS = ["label_noise", "ambiguous_classes", "title_misleading", "image_unclear", "model_error"]
MODEL = "fusion_img_txt_val"


def grid(df: pd.DataFrame, path, title: str):
    n = len(df)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 3.2))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), df.itertuples()):
        ax.imshow(Image.open(ROOT / r.image_path))
        ax.set_title(f"#{r.row} id {r.id}\nT:{r.true_label} P:{r.predicted_label} ({r.confidence:.2f})\n{r.title[:34]}",
                     fontsize=6.5)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    cfg = load_config()
    res, art, t, seed = cfg["paths"]["results"], cfg["paths"]["artifacts"], cfg["target"], cfg["seed"]
    splits, labels = load_splits(cfg)
    va = splits["val"].reset_index(drop=True)
    proba = np.load(art / f"{MODEL}_proba.npy")
    lab = np.array(labels)
    va["predicted_label"] = lab[proba.argmax(1)]
    va["confidence"] = proba.max(1)
    va["true_label"] = va[t]
    wrong = va[va.predicted_label != va.true_label]
    conf = wrong.sort_values("confidence", ascending=False).head(50).assign(selection="most_confident")
    rand = wrong.drop(conf.index).sample(50, random_state=seed).assign(selection="random")
    sheet = pd.concat([conf, rand]).reset_index(drop=True)
    sheet.insert(0, "row", range(1, len(sheet) + 1))
    sheet = sheet[["row", "id", "image_path", "title", "gender", "articleType", "baseColour", "true_label",
                   "predicted_label", "confidence", "selection"]].assign(
        cause_tag="", note="", tagged_by="", reviewed_by_human="no")
    out = res / "error_sheet.csv"
    if out.exists():  # never overwrite tags already written
        old = pd.read_csv(out)
        if old["cause_tag"].notna().any():
            print("error_sheet.csv already tagged; not overwriting")
            sheet = old
    sheet.to_csv(out, index=False)
    for i in range(0, len(sheet), 25):
        grid(sheet.iloc[i:i + 25], res / f"error_grid_{i // 25 + 1}.png", f"{MODEL} errors, rows {i + 1}-{i + 25}")
    (res / "error_grid.png").write_bytes((res / "error_grid_1.png").read_bytes())

    cm = pd.crosstab(va.true_label, va.predicted_label)
    pairs = [(a, b, int(cm.loc[a, b])) for a in cm.index for b in cm.columns if a != b and cm.loc[a, b] > 0]
    pairs.sort(key=lambda x: -x[2])
    print(f"{len(wrong)} wrong of {len(va)} val items")
    print("top confused (true -> pred):", pairs[:5])
    (res / "error_confusions.json").write_text(json.dumps({"n_wrong": len(wrong), "n_val": len(va),
                                                           "top_confused_true_to_pred": pairs[:5]}, indent=2))


if __name__ == "__main__":
    main()
