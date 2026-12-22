"""Zip the LaTeX report + the figures it uses, ready to upload to Overleaf (New Project -> Upload Project).

    python scripts/package_report.py
"""
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
tex = (ROOT / "reports" / "report" / "main.tex").read_text(encoding="utf-8")
figs = sorted({part.split("]{", 1)[1].split("}")[0] for part in tex.split("includegraphics[")[1:]})
out = ROOT / "reports" / "report" / "overleaf_report.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "reports" / "report" / "main.tex", "main.tex")
    for f in figs:
        z.write(ROOT / "reports" / "figures" / f, f"figures/{f}")
print(out)
print(figs)
