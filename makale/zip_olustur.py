"""Builds makale/makale_overleaf.zip (main.tex + figures) for upload to Overleaf.

The author's e-mail is kept out of the public repository: if makale/.yazar_eposta exists (git-ignored, one line with the
address), it is added to the \\thanks line of main.tex inside the zip only.
    python makale/zip_olustur.py
"""
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURES = ["training_curves.pdf", "listening_scores.pdf", "paired_differences.pdf"]
ANCHOR = "Ankara, T\\\"urkiye.}}"

tex = open(os.path.join(HERE, "main.tex"), encoding="utf-8").read()
email_file = os.path.join(HERE, ".yazar_eposta")
if os.path.exists(email_file):
    email = open(email_file, encoding="utf-8").read().strip()
    if tex.count(ANCHOR) != 1:
        raise SystemExit("zip_olustur: \\thanks line not found in main.tex")
    tex = tex.replace(ANCHOR, f"Ankara, T\\\"urkiye\n(e-mail: {email}).}}}}")

out = os.path.join(HERE, "makale_overleaf.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("main.tex", tex)
    for name in FIGURES:
        z.write(os.path.join(HERE, "figures", name), f"figures/{name}")
print("zip_olustur:", out, "(e-mail added)" if os.path.exists(email_file) else "(no e-mail file)")
