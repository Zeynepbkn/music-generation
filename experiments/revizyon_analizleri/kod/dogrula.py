"""The rebuilt rolls and transcriptions must give the per-clip values saved on 8 Dec 2026."""
import pandas as pd
from ortak_r import ANA, OLCUM
a = pd.read_csv(f"{OLCUM}/takip.csv")
b = pd.read_csv(f"{ANA}/olcumler/nota_kesitler.csv")
for s in ("gercek", "vae_tavan", "seslestirici", "zincir"):
    x = a[(a.system == s) & (a.against == "input")].set_index("clip")
    y = b[b.system == s].set_index("clip").loc[x.index]
    print(s, "max |diff| note F1", (x.note_f - y.nota_f1).abs().max(), "frame F1", (x.frame_f - y.kare_f1).abs().max(),
          "clips differing", int(((x.note_f - y.nota_f1).abs() > 1e-6).sum()))
