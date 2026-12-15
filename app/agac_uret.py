"""Arka plandaki söğüt ağacını çizer ve app/agac.svg olarak yazar.

Gövde ve dallar sivrilen şekillerdir, söğüt dalları uzun uzun sarkar ve üzerlerinde notalar asılıdır.
Her sarkan dal, üzerindeki notalarla birlikte bir <g class="nota"> grubudur; arayüz bunları sallar.
Çalıştırma:  python app/agac_uret.py
"""
import math
import os
import random

W, H = 1600, 900
rng = random.Random(5)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agac.svg")


def bez(c, t):
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = c
    u = 1 - t
    return (u**3 * x0 + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x3,
            u**3 * y0 + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y3)


def tangent(c, t):
    a, b = bez(c, max(0, t - 0.01)), bez(c, min(1, t + 0.01))
    d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
    return (b[0] - a[0]) / d, (b[1] - a[1]) / d


def tapered(c, w0, w1, n=28):
    """Bir eğriyi, kalınlığı w0'dan w1'e azalan dolu bir şekle çevirir."""
    left, right = [], []
    for i in range(n + 1):
        t = i / n
        x, y = bez(c, t)
        tx, ty = tangent(c, t)
        w = (w0 + (w1 - w0) * t ** 0.8) / 2
        left.append((x - ty * w, y + tx * w))
        right.append((x + ty * w, y - tx * w))
    pts = left + right[::-1]
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"


def twig(parent, t, dx1, dy1, dx2, dy2, dx3, dy3):
    x, y = bez(parent, t)
    return [(x, y), (x + dx1, y + dy1), (x + dx2, y + dy2), (x + dx3, y + dy3)]


# ---------------------------------------------------------------- gövde ve kökler
trunk = ("M1175 905 C1215 820 1238 735 1244 650 C1250 575 1236 520 1246 462 "
         "C1262 420 1300 400 1340 404 C1385 408 1408 440 1410 480 C1414 540 1402 585 1410 650 "
         "C1420 740 1450 830 1495 905 Z")
bark = []
for _ in range(16):
    x = rng.uniform(1252, 1402)
    y0 = rng.uniform(470, 760)
    ln = rng.uniform(60, 170)
    bark.append(f'<path d="M{x:.0f} {y0:.0f} C{x - rng.uniform(-14, 14):.0f} {y0 + ln * 0.35:.0f} '
                f'{x + rng.uniform(-14, 14):.0f} {y0 + ln * 0.7:.0f} {x + rng.uniform(-8, 8):.0f} {y0 + ln:.0f}"/>')
knot = '<ellipse cx="1330" cy="620" rx="15" ry="24" fill="#8a8466" opacity="0.55"/>'
roots_c = [
    ([(1230, 850), (1150, 880), (1060, 868), (900, 898)], 34, 5),
    ([(1250, 870), (1190, 896), (1110, 890), (1030, 900)], 18, 3),
    ([(1215, 820), (1120, 835), (1010, 805), (860, 855)], 22, 4),
    ([(1440, 850), (1510, 884), (1570, 868), (1625, 898)], 34, 5),
    ([(1425, 872), (1490, 896), (1550, 890), (1610, 900)], 18, 3),
]

# ---------------------------------------------------------------- ana dallar ve ince dallar
limbs = [
    ([(1295, 470), (1230, 350), (1060, 250), (830, 300)], 52, 9),
    ([(1335, 440), (1320, 320), (1200, 190), (990, 165)], 46, 8),
    ([(1380, 450), (1450, 350), (1530, 290), (1600, 330)], 38, 7),
    ([(1280, 560), (1150, 525), (985, 470), (760, 530)], 34, 6),
    ([(1330, 430), (1305, 310), (1255, 215), (1170, 190)], 30, 7),
]
twigs = []
for c, w0, w1 in list(limbs):
    for _ in range(3):
        t = rng.uniform(0.3, 0.85)
        s = rng.choice((-1, 1))
        twigs.append((twig(c, t, rng.uniform(-70, -20), -rng.uniform(40, 90) * s, rng.uniform(-150, -70),
                            -rng.uniform(20, 110) * s, rng.uniform(-240, -140), rng.uniform(-30, 60)), 14, 3))
branches = limbs + twigs

# ---------------------------------------------------------------- sarkan söğüt dalları + notalar
GREENS = ["#5f9e7a", "#7fb88a", "#9cc47a", "#6aa89a", "#88b878", "#4f9170"]
NOTES = "♪♫♬♩"
strands = []
for c, w0, w1 in branches:
    count = int(22 if w0 > 30 else 13)
    for k in range(count):
        t = 0.18 + 0.8 * (k + rng.uniform(0.0, 0.8)) / count
        x, y = bez(c, t)
        length = rng.uniform(130, 430) * (0.6 + 0.4 * min(1, (y + 120) / 450))
        length = min(length, 880 - y)
        if length < 70:
            continue
        drift = rng.uniform(-45, 45)
        ex, ey = x + drift, y + length
        c1 = (x + drift * 0.1 + rng.uniform(-20, 20), y + length * 0.33)
        c2 = (x + drift * 0.9 + rng.uniform(-28, 28), y + length * 0.7)
        strand = [(x, y), c1, c2, (ex, ey)]
        parts = [f'<path d="M{x:.0f} {y:.0f} C{c1[0]:.0f} {c1[1]:.0f} {c2[0]:.0f} {c2[1]:.0f} {ex:.0f} {ey:.0f}" class="ip"/>']
        n = max(2, int(length / 62))
        for j in range(n):
            tt = (j + 0.6) / n
            px, py = bez(strand, tt)
            side = 1 if j % 2 else -1
            size = rng.uniform(15, 22) if j < n - 1 else rng.uniform(24, 34)
            rot = side * rng.uniform(8, 30)
            nx, ny = px + side * rng.uniform(5, 12), py
            parts.append(f'<text x="{nx:.0f}" y="{ny:.0f}" font-size="{size:.0f}" fill="{rng.choice(GREENS)}" '
                         f'transform="rotate({rot:.0f} {nx:.0f} {ny:.0f})">{rng.choice(NOTES)}</text>')
        leaf_n = max(3, int(length / 31))
        for j in range(leaf_n):
            px, py = bez(strand, (j + rng.uniform(0.15, 0.95)) / leaf_n)
            side = rng.choice((-1, 1))
            ang = 90 + side * rng.uniform(12, 55)
            parts.append(f'<use href="#y{rng.randint(1, 3)}" class="g{rng.randint(1, 5)}" '
                         f'transform="translate({px + side * 2:.0f} {py:.0f}) rotate({ang:.0f})"/>')
        strands.append(f'<g class="nota">{"".join(parts)}</g>')

# ---------------------------------------------------------------- dallarda gür yapraklar (uçlarda daha sık)
foliage = []
for c, w0, w1 in branches:
    n = int(88 if w0 > 30 else 46)
    for _ in range(n):
        t = min(1.0, rng.betavariate(2.2, 1.4))           # uca doğru yoğunlaşır
        x, y = bez(c, t)
        x += rng.uniform(-18, 18)
        y += rng.uniform(-14, 20)
        ang = rng.uniform(20, 160)
        foliage.append(f'<use href="#y{rng.randint(1, 3)}" class="g{rng.randint(1, 5)}" '
                       f'transform="translate({x:.0f} {y:.0f}) rotate({ang:.0f})"/>')

# ---------------------------------------------------------------- çimenler: ince, kısa çizgiler; ucunda küçük birer nota
grass = []
x = -20.0
while x < W + 20:
    near = 1 - min(1.0, abs(x - 1330) / 520)          # ağacın dibinde daha sık ve daha uzun
    x += rng.uniform(5, 9) * (1.25 - 0.7 * near)
    h = rng.uniform(26, 62) + near * rng.uniform(10, 50)
    lean = rng.uniform(-16, 16)
    y0 = H + 2
    tip = (x + lean, y0 - h)
    bend = rng.uniform(-9, 9)
    path = (f'<path d="M{x:.0f} {y0:.0f} C{x + bend:.0f} {y0 - h * 0.4:.0f} {tip[0] - bend:.0f} {y0 - h * 0.75:.0f} '
            f'{tip[0]:.0f} {tip[1]:.0f}" class="sap"/>')
    size = rng.uniform(13, 20)
    note = (f'<text x="{tip[0] + 4:.0f}" y="{tip[1] + size * 0.3:.0f}" font-size="{size:.0f}" fill="{rng.choice(GREENS)}">'
            f'{rng.choice(NOTES)}</text>')
    grass.append(f'<g class="cim">{path}{note}</g>')

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice">
<defs>
<linearGradient id="kabuk" x1="0" x2="1"><stop offset="0" stop-color="#9c9474"/><stop offset=".45" stop-color="#c4bb9b"/><stop offset="1" stop-color="#8f8b6d"/></linearGradient>
<path id="y1" d="M0 0C3 -3 8 -3 13 0C8 3 3 3 0 0Z"/><path id="y2" d="M0 0C4 -4 11 -4 18 0C11 4 4 4 0 0Z"/><path id="y3" d="M0 0C5 -5 14 -5 24 0C14 5 5 5 0 0Z"/>
<linearGradient id="dal" x1="0" x2="1"><stop offset="0" stop-color="#b3aa88"/><stop offset="1" stop-color="#9b9575"/></linearGradient>
</defs>
<style>use{{opacity:.74}}.g1{{fill:#6fae85}}.g2{{fill:#8cc08a}}.g3{{fill:#a3c97f}}.g4{{fill:#5f9e7a}}.g5{{fill:#7db89a}}.ip{{fill:none;stroke:#79a985;stroke-width:1.5;stroke-linecap:round;opacity:.7}}text{{font-weight:700;opacity:.88}}.sap{{fill:none;stroke:#6fa57e;stroke-width:1.3;stroke-linecap:round;opacity:.8}}.kabuk path{{fill:none;stroke:#d8d1b3;stroke-width:3;stroke-linecap:round;opacity:.55}}</style>
<g opacity=".72">
{"".join(f'<path d="{tapered(c, a, b)}" fill="url(#kabuk)"/>' for c, a, b in roots_c)}
<path d="{trunk}" fill="url(#kabuk)"/>
{"".join(f'<path d="{tapered(c, a, b)}" fill="url(#dal)"/>' for c, a, b in branches)}
<g class="kabuk">{"".join(bark)}</g>{knot}
</g>
<g class="yap">{"".join(foliage)}</g>
{"".join(strands)}
{"".join(grass)}
</svg>'''
with open(OUT, "w", encoding="utf-8") as f:
    f.write(svg)
print("yazıldı:", OUT, f"{len(svg) // 1024} KB,", len(strands), "sarkan dal,", len(foliage), "dal yaprağı,", len(grass), "çimen")
