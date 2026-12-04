import argparse
import json
from pathlib import Path
import pandas as pd
from .diagnostics import diagnose_from_tables, load_base_tables
from .recommend import recommend
from .fusion import run_fusion
from .report import write_json, write_html


def _advise(args):
    diag = diagnose_from_tables(args.base, args.labels)
    rec = recommend(diag, tau=args.tau)
    out = Path(args.out)
    write_json(diag, rec, out)
    write_html(diag, rec, out)
    print(f"strategy={rec.strategy} dispersion={rec.dispersion:.3f} confidence={rec.confidence}")
    print(f"saved: {out}")


def _run(args):
    diag = diagnose_from_tables(args.base, args.labels)
    rec = recommend(diag, tau=args.tau)
    strategy = rec.strategy if args.strategy == "auto" else args.strategy
    if strategy not in {"simple_mean", "rwaf"}:
        raise SystemExit(f"strategy must be auto, simple_mean or rwaf; got {strategy}")
    ids, mods, P, A, y = load_base_tables(args.base, args.labels)
    reliability = [x.reliability for x in diag.per_modality]
    pred = run_fusion(P, A, reliability, strategy, beta=args.beta, epsilon=args.epsilon)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, pid in enumerate(ids):
        row = {"patient": pid, "predicted_class": int(pred[i].argmax())}
        for k, val in enumerate(pred[i]):
            row[f"p_{k}"] = float(val)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "predictions.tsv", sep="\t", index=False)
    summary = {
        "strategy": strategy,
        "recommended": rec.to_dict(),
        "beta": args.beta,
        "epsilon": args.epsilon,
        "n": len(ids),
    }
    (out / "fusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"strategy={strategy} saved: {out}")


def main():
    ap = argparse.ArgumentParser(prog="avail-omics fusion")
    sub = ap.add_subparsers(dest="command", required=True)

    adv = sub.add_parser("advise")
    adv.add_argument("--base", required=True)
    adv.add_argument("--labels", required=True)
    adv.add_argument("--out", required=True)
    adv.add_argument("--tau", type=float, default=0.10)
    adv.set_defaults(func=_advise)

    run = sub.add_parser("run")
    run.add_argument("--base", required=True)
    run.add_argument("--labels", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--strategy", default="auto", choices=["auto", "simple_mean", "rwaf"])
    run.add_argument("--tau", type=float, default=0.10)
    run.add_argument("--beta", type=float, default=2.0)
    run.add_argument("--epsilon", type=float, default=0.3)
    run.set_defaults(func=_run)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
