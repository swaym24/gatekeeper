"""Evaluate on the held-out test split (PDF step 5).

  python -m src.evaluate --manifest data/processed/xray/manifest_split.csv --name xray

CT/MRI are scored per SERIES (slice probabilities averaged), X-ray per image. Writes to reports/:
  metrics_<name>.json        everything below, machine-readable
  summary_<name>.md          the numbers for the slides
  confusion_<name>.png       confusion matrix (colour = row %, numbers = counts)
  reliability_<name>.png     calibration before/after temperature scaling
  coverage_<name>.png        accuracy vs how many cases are auto-accepted (abstain trade-off)
  failures_<name>.png/.md    the most confident mistakes, with images
  preds_<name>_test.csv      per-case prediction, confidence, header, review flag, class probabilities
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .labels import header_to_class
from .model import load_model
from .train import ManifestDS, build_model, pick_device, predict_logits  # noqa: F401


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single scalar T minimising validation NLL. Optimised in log space so T stays positive."""
    lg, yy = torch.tensor(logits, dtype=torch.float32), torch.tensor(y)
    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(lg / log_t.exp(), yy)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20).item())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list]:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "conf": float(conf[m].mean()), "acc": float(acc[m].mean())})
    return float(e), rows


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """95 % range for macro-F1 and accuracy by resampling the test cases. Small classes make
    single numbers look more certain than they are; this shows how much they could move."""
    rng = np.random.default_rng(seed)
    f1s, accs = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        f1s.append(f1_score(y[i], pred[i], average="macro", labels=np.unique(y[i]), zero_division=0))
        accs.append((y[i] == pred[i]).mean())
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"macro_f1_95": q(f1s), "accuracy_95": q(accs), "n_boot": n_boot}


def failure_montage(rows: list[dict], path: Path, thumb: int = 160) -> None:
    if not rows:
        return
    cols = min(4, len(rows))
    canvas = Image.new("RGB", (cols * thumb, ((len(rows) + cols - 1) // cols) * (thumb + 34)), "white")
    d = ImageDraw.Draw(canvas)
    for k, r in enumerate(rows):
        x, y = (k % cols) * thumb, (k // cols) * (thumb + 34)
        canvas.paste(Image.open(r["image"]).convert("RGB").resize((thumb - 4, thumb - 4)), (x + 2, y + 2))
        d.text((x + 4, y + thumb), f"true {r['truth']}\npred {r['pred']} ({r['confidence']:.2f})", fill="black")
    canvas.save(path)


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + " --- |" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        out.append("| " + " | ".join([str(idx)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.70, help="below this confidence a case goes to human review")
    args = ap.parse_args()

    device = pick_device()
    model, ck = load_model(f"models/{args.name}.pt", device)
    classes, size = ck["classes"], ck.get("img_size", 224)

    df = pd.read_csv(args.manifest, dtype={"series": str, "patient": str})
    va = df[df.split == "val"].reset_index(drop=True)
    te = df[df.split == args.split].reset_index(drop=True)
    lg_va, y_va = predict_logits(model, DataLoader(ManifestDS(va, classes, False, size), args.bs), device)
    lg_te, _ = predict_logits(model, DataLoader(ManifestDS(te, classes, False, size), args.bs), device)
    T = fit_temperature(lg_va, y_va)

    is_series = "slice_idx" in te and te["slice_idx"].notna().any()
    header_col = te["BodyPartExamined"] if "BodyPartExamined" in te else pd.Series([None] * len(te))
    if is_series:  # average slice probabilities within each series
        te["_i"] = np.arange(len(te))
        groups = list(te.groupby("series", sort=True)["_i"])

        def per_unit(p):
            return np.stack([p[idx.values].mean(0) for _, idx in groups])
        units = pd.DataFrame({
            "unit": [s for s, _ in groups],
            "label": [te.at[idx.values[0], "label"] for _, idx in groups],
            "header": [header_col.iloc[idx.values[0]] for _, idx in groups],
            "image": [te.at[idx.values[len(idx) // 2], "image"] for _, idx in groups],
            "n_slices_used": [len(idx) for _, idx in groups]})
        probs_raw, probs = per_unit(softmax(lg_te)), per_unit(softmax(lg_te, T))
        slice_pred = softmax(lg_te, T).argmax(1)
        units["slice_agreement"] = [float((slice_pred[idx.values] == probs[k].argmax()).mean()) for k, (_, idx) in enumerate(groups)]
        unit_name = "series"
    else:
        units = pd.DataFrame({"unit": te["image"], "label": te["label"], "header": header_col.values, "image": te["image"]})
        probs_raw, probs = softmax(lg_te), softmax(lg_te, T)
        unit_name = "image"

    unit_pl = "series" if unit_name == "series" else "images"
    y = units["label"].map(classes.index).values
    pred, conf = probs.argmax(1), probs.max(1)
    present = np.unique(y)
    macro = float(f1_score(y, pred, average="macro", labels=present, zero_division=0))
    acc = float((pred == y).mean())
    cr = classification_report(y, pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    ci = bootstrap_ci(y, pred)
    ece_raw, _ = ece(probs_raw, y)
    ece_cal, bins = ece(probs, y)

    # Abstain: cases under the threshold go to a human
    cov = []
    for th in np.round(np.arange(0.30, 0.96, 0.05), 2):
        m = conf >= th
        cov.append({"threshold": float(th), "coverage": float(m.mean()),
                    "accuracy_on_accepted": float((pred[m] == y[m]).mean()) if m.any() else None})
    accepted = conf >= args.threshold
    abstain = {"threshold": args.threshold, "auto_accepted": float(accepted.mean()),
               "accuracy_on_accepted": float((pred[accepted] == y[accepted]).mean()) if accepted.any() else None,
               "sent_to_review": int((~accepted).sum()),
               "errors_caught_by_review": int(((pred != y) & ~accepted).sum()), "errors_total": int((pred != y).sum())}

    # Header audit: header vs truth (data quality) and header vs model (what the gatekeeper would flag)
    hdr_cls = np.array([header_to_class(v, classes) for v in units["header"]], dtype=object)
    has = np.array([h is not None for h in hdr_cls])
    pred_names = np.array([classes[i] for i in pred], dtype=object)
    truth_names = units["label"].values
    audit = {"unit": unit_name, "n": int(len(y)), "header_filled": float(has.mean()),
             "header_wrong_vs_truth": float((hdr_cls[has] != truth_names[has]).mean()) if has.any() else None,
             "flagged_header_vs_model_mismatch": int((has & (hdr_cls != pred_names)).sum())}

    # Confused pairs = "visually similar classes" (PDF step 2/5)
    off = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    off.sort(key=lambda t: -t[2])

    wrong = np.where(pred != y)[0]
    worst = wrong[np.argsort(-conf[wrong])][:20]
    failures = [{"unit": str(units.at[i, "unit"]), "image": units.at[i, "image"], "truth": classes[y[i]],
                 "pred": classes[pred[i]], "confidence": float(conf[i]), "header": None if hdr_cls[i] is None else str(units.at[i, "header"])}
                for i in worst]

    rep = Path("reports")
    rep.mkdir(exist_ok=True)
    preds = units.copy()
    preds["truth"], preds["pred"], preds["confidence"] = truth_names, pred_names, conf
    preds["header_class"] = hdr_cls
    preds["needs_review"] = ~accepted
    preds["header_mismatch"] = has & (hdr_cls != pred_names)
    for k, c in enumerate(classes):
        preds[f"prob_{c}"] = probs[:, k]
    preds.to_csv(rep / f"preds_{args.name}_{args.split}.csv", index=False)

    out = {"name": args.name, "split": args.split, "unit": unit_name, "n": int(len(y)), "classes": classes,
           "macro_f1": macro, "accuracy": acc, "ci": ci, "temperature": T, "ece_before_scaling": ece_raw, "ece_after_scaling": ece_cal,
           "per_class": {c: cr[c] for c in classes}, "confusion_matrix": cm.tolist(), "most_confused": off[:10],
           "reliability_bins": bins, "coverage_curve": cov, "abstain": abstain, "header_audit": audit, "worst_failures": failures}
    json.dump(out, open(rep / f"metrics_{args.name}.json", "w"), indent=2)

    # ---- plots
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(classes), 0.6 + 0.65 * len(classes)))
    ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if rown[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{args.name} test ({len(y)} {unit_pl}): macro-F1 {macro:.3f}")
    fig.tight_layout()
    fig.savefig(rep / f"confusion_{args.name}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], "--", c="grey", label="perfect")
    _, bins_raw = ece(probs_raw, y)
    ax.plot([b["conf"] for b in bins_raw], [b["acc"] for b in bins_raw], "o-", alpha=0.5, label=f"raw (ECE {ece_raw:.3f})")
    ax.plot([b["conf"] for b in bins], [b["acc"] for b in bins], "o-", label=f"T={T:.2f} (ECE {ece_cal:.3f})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(rep / f"reliability_{args.name}.png", dpi=150)
    plt.close(fig)

    ok = [c for c in cov if c["accuracy_on_accepted"] is not None]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([c["coverage"] for c in ok], [c["accuracy_on_accepted"] for c in ok], "o-")
    for c in ok:
        if c["threshold"] in (0.5, 0.7, 0.9):
            ax.annotate(f"t={c['threshold']}", (c["coverage"], c["accuracy_on_accepted"]), fontsize=8)
    ax.set_xlabel("Share of cases auto-accepted")
    ax.set_ylabel("Accuracy on auto-accepted")
    ax.set_title("Abstain trade-off")
    fig.tight_layout()
    fig.savefig(rep / f"coverage_{args.name}.png", dpi=150)
    plt.close(fig)

    failure_montage(failures[:12], rep / f"failures_{args.name}.png")
    (rep / f"failures_{args.name}.md").write_text(
        "# Most confident mistakes\n\n| Truth | Predicted | Confidence | Header |\n| --- | --- | --- | --- |\n" +
        "\n".join(f"| {f['truth']} | {f['pred']} | {f['confidence']:.2f} | {f['header'] or '(missing)'} |" for f in failures))

    per_class = pd.DataFrame({c: {"precision": cr[c]["precision"], "recall": cr[c]["recall"], "f1": cr[c]["f1-score"],
                                  "support": int(cr[c]["support"])} for c in classes}).T
    per_class.index.name = "class"
    acc_acc = abstain["accuracy_on_accepted"]
    summary = [f"# {args.name}: held-out test set ({len(y)} {unit_pl}, patients never seen in training)", "",
               "| Metric | Value |", "| --- | --- |",
               f"| Macro-F1 | {macro:.3f} (95% range {ci['macro_f1_95'][0]:.3f} to {ci['macro_f1_95'][1]:.3f}) |",
               f"| Accuracy | {acc:.3f} (95% range {ci['accuracy_95'][0]:.3f} to {ci['accuracy_95'][1]:.3f}) |",
               f"| Calibration error (ECE) before / after temperature scaling | {ece_raw:.3f} / {ece_cal:.3f} (T={T:.2f}) |",
               f"| Auto-accepted at confidence >= {args.threshold} | {abstain['auto_accepted']:.0%} |",
               f"| Accuracy on auto-accepted | {acc_acc:.3f} |" if acc_acc is not None else "| Accuracy on auto-accepted | n/a |",
               f"| Sent to human review | {abstain['sent_to_review']} (catching {abstain['errors_caught_by_review']} of {abstain['errors_total']} errors) |",
               f"| BodyPartExamined filled | {audit['header_filled']:.0%} |",
               f"| Header disagrees with truth (where filled) | {audit['header_wrong_vs_truth']:.0%} |" if audit["header_wrong_vs_truth"] is not None else "| Header disagrees with truth | header empty |",
               "", "## Per class", "", md_table(per_class), "",
               "## Most confused pairs", ""] + [f"- {a} predicted as {b}: {n}" for a, b, n in off[:5]]
    (rep / f"summary_{args.name}.md").write_text("\n".join(summary))
    print("\n".join(summary[4:12]))
    print(f"\n-> reports/summary_{args.name}.md and plots in reports/")


if __name__ == "__main__":
    main()
