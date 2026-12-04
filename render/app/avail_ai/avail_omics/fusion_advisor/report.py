import json
from pathlib import Path
from .schemas import DiagnosticResult, Recommendation


def write_json(diag: DiagnosticResult, rec: Recommendation, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "recommendation.json").write_text(
        json.dumps({"diagnostics": diag.to_dict(), "recommendation": rec.to_dict()}, indent=2),
        encoding="utf-8",
    )


def write_html(diag: DiagnosticResult, rec: Recommendation, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = "".join(
        f"<tr><td>{m.modality}</td><td>{m.n_available}</td><td>{m.auc:.3f}</td><td>{m.reliability:.3f}</td></tr>"
        for m in diag.per_modality
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Dr. AVAIL Fusion Advisor</title>
<style>body{{font-family:Times New Roman,serif;max-width:900px;margin:40px auto;line-height:1.5}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:6px;text-align:left}}th{{background:#0B1B2B;color:#fff}}</style>
</head><body>
<h1>Dr. AVAIL Fusion Advisor</h1>
<p><b>Recommendation:</b> {rec.strategy}</p>
<p><b>Reliability dispersion:</b> {rec.dispersion:.3f} (threshold {rec.threshold:.2f})</p>
<p><b>Reason:</b> {rec.reason}</p>
<p><b>Confidence:</b> {rec.confidence}</p>
<h2>Modality diagnostics</h2>
<table><tr><th>Modality</th><th>n available</th><th>AUC</th><th>Reliability</th></tr>{rows}</table>
<h2>Warnings</h2><ul>{''.join(f'<li>{w}</li>' for w in rec.warnings)}</ul>
<p><i>Research software. Not a medical device. No clinical utility claim.</i></p>
</body></html>"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")
