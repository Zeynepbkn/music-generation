# How predictable is level 1 from level 0 (same frame +-1)? A tiny MLP, many tracks; held-out tracks for the loss.
import sys, os, glob, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
files = sorted(glob.glob("data/cache/tokens/vqvae_rvq4_x4_main/*.npy"))
rng = np.random.default_rng(0); rng.shuffle(files)
load = lambda fs: np.concatenate([np.load(f).astype(np.int64) for f in fs], axis=1)
tr, te = torch.from_numpy(load(files[:400])).cuda(), torch.from_numpy(load(files[400:450])).cuda()
class P(nn.Module):
    def __init__(s):
        super().__init__(); s.e = nn.Embedding(1024, 256); s.m = nn.Sequential(nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, 1024))
    def forward(s, l0, i): return s.m(torch.cat([s.e(l0[i - 1]), s.e(l0[i]), s.e(l0[i + 1])], -1))
for lv in (1, 2):
    m = P().cuda(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for s in range(1500):
        i = torch.randint(1, tr.shape[1] - 1, (4096,), device="cuda")
        loss = F.cross_entropy(m(tr[0], i), tr[lv, i]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        i = torch.arange(1, te.shape[1] - 1, device="cuda")
        print("level", lv, "train", round(float(loss), 3), "heldout", round(float(F.cross_entropy(m(te[0], i), te[lv, i])), 3))
