#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AVAIL Research Platform generic pipeline (thin wrapper over avail_ai.generic).

    python run_generic.py --data-root mydata --out results
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "avail_ai"))

from avail_ai.generic import run_generic_pipeline  # noqa: E402


def _run_fusion(out_dir, data_root, rule, explain):
    import json
    from pathlib import Path
    import pandas as pd
    from avail_ai.fusion_advisor.diagnostics import diagnose_from_tables
    from avail_ai.fusion_advisor.recommend import recommend
    from avail_ai.fusion_advisor.fusion import run_fusion

    meta = data_root / "metadata.tsv"
    if not meta.exists():
        meta = data_root / "metadata.csv"
    base = out_dir / "base_predictions_generic.tsv"
    subject_classes = out_dir / "subject_classes.tsv"
    if not meta.exists() or not base.exists():
        raise FileNotFoundError("metadata or base predictions not found")
    if not subject_classes.exists():
        raise FileNotFoundError(
            "subject_classes.tsv not found; refusing to rebuild labels from metadata")

    # The generic pipeline keeps the top three classes in frequency order. Its
    # authoritative patient -> y -> class map is subject_classes.tsv. Fusion
    # must use that map, not a fresh alphabetical map over raw metadata.
    cls = pd.read_csv(subject_classes, sep="\t")
    needed = {"patient", "y", "class"}
    if not needed.issubset(cls.columns):
        raise ValueError("subject_classes.tsv must contain patient, y, class")
    cls = cls.drop_duplicates("patient")
    class_rows = (cls[["y", "class"]].drop_duplicates()
                  .sort_values("y").reset_index(drop=True))
    classes = [str(x) for x in class_rows["class"].tolist()]
    k = len(classes)
    labels = cls[["patient", "y"]].copy()
    labels["patient"] = labels["patient"].astype(str)
    labels["y"] = labels["y"].astype(int)

    base_df = pd.read_csv(base, sep="\t")
    base_df["patient"] = base_df["patient"].astype(str)
    base_ids = set(base_df["patient"])
    labels = labels[labels["patient"].isin(base_ids)].copy()
    if labels.empty:
        raise ValueError("no labelled base-prediction patients found")
    if labels["y"].max() >= k or labels["y"].min() < 0:
        raise ValueError("label index outside the base-prediction class range")
    labels_path = out_dir / "fusion_labels.tsv"
    labels.to_csv(labels_path, sep="\t", index=False)

    diag = diagnose_from_tables(str(base), str(labels_path))
    rec = recommend(diag, tau=0.10)
    strategy = rec.strategy if rule == "auto" else rule
    ids, mods, P, A, y = _load_fusion_base(base, labels_path)
    reliability = [m.reliability for m in diag.per_modality]
    pred = run_fusion(P, A, reliability, strategy)
    rows = []
    for i, pid in enumerate(ids):
        row = {"patient": pid, "predicted_class": int(pred[i].argmax()),
               "predicted_label": classes[int(pred[i].argmax())]}
        for j, cname in enumerate(classes):
            row[f"p_{j}"] = float(pred[i][j])
            row[f"p_{cname}"] = float(pred[i][j])
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "fusion_predictions.tsv", sep="\t", index=False)
    payload = {
        "requested_rule": rule,
        "applied_strategy": strategy,
        "classes": classes,
        "K": k,
        "n": int(len(ids)),
        "advisor": rec.to_dict(),
        "reliability": reliability,
        "beta": 2.0,
        "epsilon": 0.3,
    }
    (out_dir / "fusion_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    if explain:
        from avail_ai.fusion_advisor.agent.tools import explain_tool
        (out_dir / "fusion_explanation.txt").write_text(
            explain_tool(rec.to_dict()) + "\n", encoding="utf-8")
    print(f"[fusion] rule={rule} applied={strategy} n={len(ids)} -> {out_dir}", flush=True)


def _load_fusion_base(base_path, labels_path):
    import numpy as np
    import pandas as pd
    base = pd.read_csv(base_path, sep="\t")
    lab = pd.read_csv(labels_path, sep="\t")
    base["patient"] = base["patient"].astype(str)
    lab["patient"] = lab["patient"].astype(str)
    ids = sorted(set(base["patient"]))
    mods = sorted(base.modality.astype(str).unique())
    K = len([c for c in base.columns if c.startswith("p_")])
    P = np.zeros((len(ids), len(mods), K), dtype=float)
    A = np.zeros((len(ids), len(mods)), dtype=bool)
    ii = {s: i for i, s in enumerate(ids)}
    mm = {s: i for i, s in enumerate(mods)}
    for _, r in base.iterrows():
        i = ii[str(r.patient)]
        j = mm[str(r.modality)]
        P[i, j] = [float(r[f"p_{k}"]) for k in range(K)]
        A[i, j] = True
    ymap = dict(zip(lab.patient, lab.y.astype(int)))
    missing = [i for i in ids if i not in ymap]
    if missing:
        raise ValueError(f"{len(missing)} base patients have no label")
    y = np.array([ymap[i] for i in ids], dtype=int)
    return ids, mods, P, A, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", default=None)
    ap.add_argument("--no-llm", action="store_true",
                    help="skip the LLM advisor step")
    ap.add_argument("--fusion-rule", default="off",
                    choices=["off", "auto", "simple_mean", "rwaf"],
                    help="optional deterministic fusion rule")
    ap.add_argument("--agent-explain", action="store_true",
                    help="write a deterministic explanation of the fusion rule")
    args = ap.parse_args()

    OUT = Path(args.out).resolve()
    out = run_generic_pipeline(args.data_root, OUT, classes=args.classes)

    if args.fusion_rule != "off":
        try:
            _run_fusion(OUT, Path(args.data_root), args.fusion_rule,
                        args.agent_explain)
        except Exception as exc:
            print(f"[fusion] skipped: {type(exc).__name__}: {exc}", flush=True)

    if not args.no_llm:
        llm_runner = ROOT / "run_llm_advisor.py"
        if llm_runner.exists():
            subprocess.run([sys.executable, str(llm_runner), "--out", str(OUT)],
                           check=False)

    print(f"[generic] DONE. Outputs: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
