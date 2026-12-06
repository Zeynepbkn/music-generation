# Within a track: when level 0 at frames (f-1, f) matches an earlier (g-1, g), how often does level k at f equal level k at g?
import glob, numpy as np
files = sorted(glob.glob("data/cache/tokens/vqvae_rvq4_x4_main/*.npy"))[::10]
hit = np.zeros(4); n = 0; found = 0; total = 0; near = np.zeros(4)
for fpath in files:
    t = np.load(fpath).astype(np.int64)
    last = {}
    for f in range(1, t.shape[1]):
        key = (t[0, f - 1], t[0, f]); total += 1
        if key in last:
            g = last[key]; found += 1; hit += t[:, f] == t[:, g]
            near += (t[:, f] == t[:, f - 1])
        last[key] = f
print("frames with an earlier level-0 bigram match:", round(found / total, 3))
print("level k equal to that earlier frame (copy rate):", np.round(hit / found, 3))
print("chance ~ 1/1024; level k equal to previous frame:", np.round(near / found, 3))
