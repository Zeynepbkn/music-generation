import sys, os, glob, numpy as np, torch, yaml
sys.path.insert(0, os.getcwd())
from src.models.fine_filler import FineFiller, mask_for_training, masked_loss
cfg = yaml.safe_load(open("configs/fine_filler.yaml"))
files = sorted(glob.glob("data/cache/tokens/vqvae_rvq4_x4_main/*.npy"))[:16]
x = torch.stack([torch.from_numpy(np.load(f)[:, :1024].astype(np.int64)) for f in files]).cuda()
# statistics: unigram entropy and repeat rate per level
for q in range(4):
    c = torch.bincount(x[:, q].flatten(), minlength=1024).float(); p = c / c.sum(); p = p[p > 0]
    print("level", q, "unigram H", float(-(p * p.log()).sum()), "repeat", float((x[:, q, 1:] == x[:, q, :-1]).float().mean()))
m = FineFiller(cfg["model"], 10).cuda()
opt = torch.optim.AdamW(m.parameters(), lr=float(sys.argv[1]))
tags = torch.ones(16, 1, dtype=torch.long).cuda()
for s in range(300):
    inp, hid = mask_for_training(x, 1, m.mask)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lo = m(inp, tags, 1)
    loss = masked_loss(lo, x[:, 1], hid)[0]
    opt.zero_grad(); loss.backward(); opt.step()
    if s % 50 == 0: print(s, float(loss))
