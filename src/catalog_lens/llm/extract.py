"""Claude attribute extraction from product titles, plus an eval harness.

Run: python -m catalog_lens.llm.extract
Responses are cached in artifacts/llm_cache.jsonl, so reruns cost nothing.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from catalog_lens.config import ROOT, load_config
from catalog_lens.data.load import load_splits
from catalog_lens.eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from catalog_lens.eval.metrics import compute_metrics, macro_f1

ATTRS = ["usage", "articleType", "baseColour"]

SYSTEM = (
    "You label fashion catalog products. Given a product title, return its usage (the occasion it is for), "
    "articleType and baseColour. Choose only from the allowed values in the schema. If the title does not "
    "state an attribute, pick the most likely value for that kind of product."
)


def label_sets(train: pd.DataFrame) -> dict[str, list[str]]:
    return {a: sorted(train[a].dropna().unique().tolist()) for a in ATTRS}


def build_schema(labels: dict[str, list[str]]) -> dict:
    return {"type": "object",
            "properties": {a: {"type": "string", "enum": labels[a]} for a in ATTRS},
            "required": ATTRS, "additionalProperties": False}


def validate(record, labels: dict[str, list[str]]) -> tuple[bool, list[str]]:
    """Return (valid, problems). Valid = dict with exactly ATTRS, each inside its label set."""
    if not isinstance(record, dict):
        return False, ["not an object"]
    problems = [f"missing {a}" for a in ATTRS if a not in record]
    problems += [f"extra key {k}" for k in record if k not in ATTRS]
    problems += [f"{a}={record[a]!r} not in label set" for a in ATTRS if a in record and record[a] not in labels[a]]
    return not problems, problems


def few_shot_examples(train: pd.DataFrame, target: str, seed: int, n: int = 5) -> list[dict]:
    """One example per usage class (n = number of classes = 5), drawn from TRAIN only."""
    rows = train.groupby(target, group_keys=False).sample(1, random_state=seed).head(n)
    return [{"title": r.title, **{a: getattr(r, a) for a in ATTRS}} for r in rows.itertuples()]


def user_prompt(title: str, examples: list[dict] | None) -> str:
    parts = []
    if examples:
        parts.append("Labeled examples:")
        parts += [f'Title: "{e["title"]}" -> {json.dumps({a: e[a] for a in ATTRS})}' for e in examples]
        parts.append("")
    parts.append(f'Title: "{title}"')
    return "\n".join(parts)


class Cache:
    def __init__(self, path: Path):
        self.path, self.lock, self.data = path, threading.Lock(), {}
        if path.exists():
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                if not is_transient(rec.get("error", "")):
                    self.data[rec["key"]] = rec

    def get(self, key):
        return self.data.get(key)

    def put(self, rec):
        with self.lock:
            self.data[rec["key"]] = rec
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")


TRANSIENT = ("RateLimitError", "InternalServerError", "APIConnectionError", "APITimeoutError", "OverloadedError")


def is_transient(err: str) -> bool:
    return any(err.startswith(t) for t in TRANSIENT)


class Extractor:
    def __init__(self, client, cfg: dict, labels: dict, cache: Cache, examples: list[dict] | None, variant: str):
        self.client, self.cfg, self.labels, self.cache = client, cfg["llm"], labels, cache
        self.schema, self.examples, self.variant = build_schema(labels), examples, variant

    def key(self, item_id) -> str:
        return f"{self.cfg['model']}|{self.variant}|{item_id}"

    def extract(self, item_id, title: str) -> dict:
        k = self.key(item_id)
        if (hit := self.cache.get(k)) is not None:
            return hit
        t0 = time.perf_counter()
        rec = {"key": k, "id": int(item_id), "variant": self.variant, "model": self.cfg["model"]}
        try:
            resp = self.client.messages.create(
                model=self.cfg["model"], max_tokens=self.cfg["max_tokens"], system=SYSTEM,
                output_config={"effort": self.cfg["effort"], "format": {"type": "json_schema", "schema": self.schema}},
                messages=[{"role": "user", "content": user_prompt(title, self.examples)}])
            text = next((b.text for b in resp.content if b.type == "text"), "")
            rec.update(raw=text, stop_reason=resp.stop_reason,
                       input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
            try:
                rec["parsed"] = json.loads(text)
            except json.JSONDecodeError:
                rec["parsed"] = None
        except Exception as e:  # recorded and counted as invalid; never silently dropped
            rec.update(error=f"{type(e).__name__}: {e}", parsed=None, input_tokens=0, output_tokens=0)
        rec["latency_s"] = time.perf_counter() - t0
        if not is_transient(rec.get("error", "")):  # rate limits / 5xx / network are retried on the next run
            self.cache.put(rec)
        return rec


def stratified_sample(df: pd.DataFrame, target: str, n: int, min_per_class: int, seed: int) -> pd.DataFrame:
    """Proportional stratified sample with a floor per class, so rare classes can be measured at all."""
    counts = df[target].value_counts()
    floor = {c: min(min_per_class, k) for c, k in counts.items()}
    rest = n - sum(floor.values())
    alloc = {c: floor[c] + int(round(rest * k / len(df))) for c, k in counts.items()}
    alloc[counts.index[0]] += n - sum(alloc.values())  # rounding fix on the largest class
    parts = [df[df[target] == c].sample(min(a, counts[c]), random_state=seed) for c, a in alloc.items()]
    return pd.concat(parts).sort_index()


def summarize(recs: list[dict], truth: pd.DataFrame, labels: dict, cfg: dict) -> dict:
    out = {"n": len(recs)}
    valid = [validate(r.get("parsed"), labels)[0] for r in recs]
    json_ok = [r.get("parsed") is not None for r in recs]
    out["valid_json_pct"] = 100 * float(np.mean(json_ok))
    out["outside_label_set_pct"] = 100 * float(np.mean([j and not v for j, v in zip(json_ok, valid)]))
    out["errors"] = sum("error" in r for r in recs)
    for a in ATTRS:
        y = truth[a].fillna("__missing__").values
        p = np.array([(r.get("parsed") or {}).get(a, "__invalid__") for r in recs], dtype=object)
        m = compute_metrics(y, p, sorted(set(y)))
        out[a] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
    lat = [r["latency_s"] for r in recs if "error" not in r]
    out["mean_latency_s"] = float(np.mean(lat)) if lat else None
    out["p95_latency_s"] = float(np.percentile(lat, 95)) if lat else None
    tin, tout = sum(r["input_tokens"] for r in recs), sum(r["output_tokens"] for r in recs)
    c = cfg["llm"]
    cost = tin / 1e6 * c["price_input_per_mtok"] + tout / 1e6 * c["price_output_per_mtok"]
    out.update(total_input_tokens=tin, total_output_tokens=tout, total_cost_usd=cost,
               cost_per_1k_items_usd=cost / len(recs) * 1000)
    return out


def main():
    load_dotenv(ROOT / ".env")
    import anthropic

    cfg = load_config()
    t, res, art = cfg["target"], cfg["paths"]["results"], cfg["paths"]["artifacts"]
    splits, usage_labels = load_splits(cfg)
    tr, va = splits["train"], splits["val"].reset_index(drop=True)
    labels = label_sets(tr)
    sample = stratified_sample(va, t, cfg["llm"]["sample_size"], cfg["llm"]["min_per_class"], cfg["seed"])
    cache = Cache(art / "llm_cache.jsonl")
    client = anthropic.Anthropic(max_retries=6)
    variants = {"zero_shot": None, "few_shot": few_shot_examples(tr, t, cfg["seed"])}
    results, preds = {}, {}
    for name, ex in variants.items():
        ext = Extractor(client, cfg, labels, cache, ex, name)
        with ThreadPoolExecutor(cfg["llm"]["max_workers"]) as pool:
            recs = list(pool.map(lambda r: ext.extract(r.id, r.title), sample.itertuples()))
        results[name] = summarize(recs, sample, labels, cfg)
        preds[name] = np.array([(r.get("parsed") or {}).get(t, "__invalid__") for r in recs], dtype=object)
        print(name, json.dumps({k: v for k, v in results[name].items()}, indent=None)[:400])

    # Trained models on the SAME 300 items (val predictions saved by earlier steps, aligned by row position)
    y = sample[t].values
    pos = sample.index.values
    f = lambda a, b: macro_f1(a, b, usage_labels)
    compare = {}
    for name, p in [("llm_zero_shot", preds["zero_shot"]), ("llm_few_shot", preds["few_shot"])] + [
            (m, np.load(res / "preds" / f"{m}.npy", allow_pickle=True)[pos])
            for m in ("tfidf_val", "cnn_val", "fusion_img_txt_val") if (res / "preds" / f"{m}.npy").exists()]:
        point, lo, hi = bootstrap_ci(y, p, f, seed=cfg["seed"])
        compare[name] = {"macro_f1_usage": point, "ci95": [lo, hi], "accuracy_usage": float((p == y).mean())}
        print(f"{name:<20} usage macro-F1={point:.4f} [{lo:.4f}, {hi:.4f}]")
    best_llm = max(("llm_zero_shot", "llm_few_shot"), key=lambda k: compare[k]["macro_f1_usage"])
    fus = np.load(res / "preds" / "fusion_img_txt_val.npy", allow_pickle=True)[pos]
    d = paired_bootstrap_diff(y, fus, preds[best_llm.replace("llm_", "")], f, seed=cfg["seed"])
    out = {"model": cfg["llm"]["model"], "effort": cfg["llm"]["effort"], "sample": {
        "n": len(sample), "class_counts": sample[t].value_counts().to_dict(),
        "method": f"proportional stratified with floor of {cfg['llm']['min_per_class']} per class"},
        "few_shot_examples": variants["few_shot"], "llm": results, "same_items_usage": compare,
        f"fusion_img_txt_minus_{best_llm}": dict(zip(["diff", "low", "high", "p_not_better"], d))}
    (res / "llm_vs_trained_val.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"fusion - {best_llm}: {[round(x, 4) for x in d]}")


if __name__ == "__main__":
    main()
