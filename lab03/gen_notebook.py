import json

def code(cell_id, src):
    lines = src.split('\n')
    source = [l + '\n' if i < len(lines)-1 else l for i, l in enumerate(lines)]
    return {"cell_type": "code", "execution_count": None,
            "id": cell_id, "metadata": {}, "outputs": [], "source": source}

def md(cell_id, src):
    lines = src.split('\n')
    source = [l + '\n' if i < len(lines)-1 else l for i, l in enumerate(lines)]
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source}

cells = []

# ── setup ─────────────────────────────────────────────────────────────────────
cells.append(code("c00", """\
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

BASE = '../lab02/Materiały-20260311'

seqs     = ['pedestrian', 'highway', 'office']
roi      = {'pedestrian': (300, 1099), 'highway': (470, 1700), 'office': (570, 2050)}
snap_at  = {'pedestrian': 600,         'highway': 1000,         'office': 1200}

def get_files(seq):
    frames = sorted(glob(f'{BASE}/{seq}/input/in*.jpg'))
    gts    = sorted(glob(f'{BASE}/{seq}/groundtruth/gt*.png'))
    return frames, gts

for s in seqs:
    frames, gts = get_files(s)
    print(f'{s}: {len(frames)} klatek')\
"""))

cells.append(code("c01", """\
def compute_f1(mask, gt):
    valid = (gt == 0) | (gt == 255)
    det   = (mask == 255)[valid]
    ref   = (gt  == 255)[valid]
    TP = np.sum( det &  ref)
    FP = np.sum( det & ~ref)
    FN = np.sum(~det &  ref)
    P  = TP/(TP+FP) if TP+FP > 0 else 0
    R  = TP/(TP+FN) if TP+FN > 0 else 0
    F1 = 2*P*R/(P+R) if P+R > 0 else 0
    return round(F1, 4)

THRESH = 20
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

def postprocess(mask):
    mask = cv2.medianBlur(mask, 3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask\
"""))

# ── 3.1 ──────────────────────────────────────────────────────────────────────
cells.append(md("m31", "## Ćwiczenie 3.1 – bufor próbek"))

cells.append(code("c31", """\
N = 60

def run_buffer(seq):
    frames, gts = get_files(seq)
    r0, r1  = roi[seq]
    snap_i  = snap_at[seq]

    IG0    = cv2.imread(frames[0], cv2.IMREAD_GRAYSCALE)
    H, W   = IG0.shape
    BUF    = np.zeros((H, W, N), dtype=np.uint8)
    iN     = 0
    scores_m, scores_d = [], []
    snap_m = snap_d = None

    for i, (fp, gp) in enumerate(zip(frames, gts)):
        IG = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        BUF[:, :, iN] = IG
        iN = (iN + 1) % N
        if i < N:
            continue

        BG_m = np.mean(BUF,   axis=2).astype(np.uint8)
        BG_d = np.median(BUF, axis=2).astype(np.uint8)

        D = cv2.absdiff(IG, BG_m)
        _, mask_m = cv2.threshold(D, THRESH, 255, cv2.THRESH_BINARY)
        mask_m = postprocess(mask_m)

        D = cv2.absdiff(IG, BG_d)
        _, mask_d = cv2.threshold(D, THRESH, 255, cv2.THRESH_BINARY)
        mask_d = postprocess(mask_d)

        if r0 <= i+1 <= r1:
            scores_m.append(compute_f1(mask_m, gt))
            scores_d.append(compute_f1(mask_d, gt))

        if i+1 == snap_i:
            snap_m = (IG, BG_m, mask_m)
            snap_d = (IG, BG_d, mask_d)

    return round(np.mean(scores_m), 4), round(np.mean(scores_d), 4), snap_m, snap_d

res_buf = {s: run_buffer(s) for s in seqs}

print(f'{"":12} {"mean":>8} {"median":>8}')
for s in seqs:
    f1m, f1d, _, _ = res_buf[s]
    print(f'{s:<12} {f1m:>8.4f} {f1d:>8.4f}')\
"""))

cells.append(code("c31b", """\
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for row, s in enumerate(seqs):
    f1m, f1d, snap_m, snap_d = res_buf[s]
    IG, _, mask_m = snap_m
    _,  _, mask_d = snap_d
    axes[row][0].imshow(IG,     cmap='gray'); axes[row][0].set_title(s)
    axes[row][1].imshow(mask_m, cmap='gray'); axes[row][1].set_title(f'mean F1={f1m}')
    axes[row][2].imshow(mask_d, cmap='gray'); axes[row][2].set_title(f'median F1={f1d}')
    for ax in axes[row]: ax.axis('off')
plt.tight_layout()
plt.show()\
"""))

# ── 3.2 ──────────────────────────────────────────────────────────────────────
cells.append(md("m32", "## Ćwiczenie 3.2 – aproksymacja sigma-delta"))

cells.append(code("c32", """\
ALPHA = 0.01

def run_sd(seq, alpha=ALPHA):
    frames, gts = get_files(seq)
    r0, r1  = roi[seq]
    snap_i  = snap_at[seq]

    first  = cv2.imread(frames[0], cv2.IMREAD_GRAYSCALE).astype(np.float32)
    BG_m   = first.copy()
    BG_d   = first.copy()
    scores_m, scores_d = [], []
    snap_m = snap_d = None

    for i, (fp, gp) in enumerate(zip(frames[1:], gts[1:]), start=1):
        IG  = cv2.imread(fp, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        gt  = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)

        BG_m  = alpha * IG + (1 - alpha) * BG_m
        BG_d += (IG > BG_d).astype(np.float32) - (IG < BG_d).astype(np.float32)

        IG8   = IG.astype(np.uint8)
        BG_m8 = np.clip(BG_m, 0, 255).astype(np.uint8)
        BG_d8 = np.clip(BG_d, 0, 255).astype(np.uint8)

        _, mask_m = cv2.threshold(cv2.absdiff(IG8, BG_m8), THRESH, 255, cv2.THRESH_BINARY)
        mask_m = postprocess(mask_m)

        _, mask_d = cv2.threshold(cv2.absdiff(IG8, BG_d8), THRESH, 255, cv2.THRESH_BINARY)
        mask_d = postprocess(mask_d)

        if r0 <= i+1 <= r1:
            scores_m.append(compute_f1(mask_m, gt))
            scores_d.append(compute_f1(mask_d, gt))

        if i+1 == snap_i:
            snap_m = (IG8, BG_m8, mask_m)
            snap_d = (IG8, BG_d8, mask_d)

    return round(np.mean(scores_m), 4), round(np.mean(scores_d), 4), snap_m, snap_d

res_sd = {s: run_sd(s) for s in seqs}

print(f'{"":12} {"SD mean":>8} {"SD median":>10}')
for s in seqs:
    f1m, f1d, _, _ = res_sd[s]
    print(f'{s:<12} {f1m:>8.4f} {f1d:>10.4f}')\
"""))

cells.append(code("c32b", """\
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for row, s in enumerate(seqs):
    f1m, f1d, snap_m, snap_d = res_sd[s]
    IG, _, mask_m = snap_m
    _,  _, mask_d = snap_d
    axes[row][0].imshow(IG,     cmap='gray'); axes[row][0].set_title(s)
    axes[row][1].imshow(mask_m, cmap='gray'); axes[row][1].set_title(f'SD mean F1={f1m}')
    axes[row][2].imshow(mask_d, cmap='gray'); axes[row][2].set_title(f'SD median F1={f1d}')
    for ax in axes[row]: ax.axis('off')
plt.tight_layout()
plt.show()\
"""))

cells.append(code("c32c", """\
# eksperyment z alpha
alphas = [0.001, 0.005, 0.01, 0.05, 0.1]
print(f'{"alpha":<6}', '  '.join(f'{s:>12}' for s in seqs))
for a in alphas:
    f1s = [run_sd(s, alpha=a)[0] for s in seqs]
    print(f'{a:<6}', '  '.join(f'{v:>12.4f}' for v in f1s))\
"""))

# ── 3.3 ──────────────────────────────────────────────────────────────────────
cells.append(md("m33", "## Ćwiczenie 3.3 – polityka aktualizacji"))

cells.append(code("c33", """\
def run_conservative(seq, alpha=ALPHA):
    frames, gts = get_files(seq)
    r0, r1  = roi[seq]
    snap_i  = snap_at[seq]

    first     = cv2.imread(frames[0], cv2.IMREAD_GRAYSCALE).astype(np.float32)
    BG_lib    = first.copy()
    BG_cons   = first.copy()
    prev_mask = np.zeros(first.shape, dtype=np.uint8)
    scores_lib, scores_cons = [], []
    snap_lib = snap_cons = None

    for i, (fp, gp) in enumerate(zip(frames[1:], gts[1:]), start=1):
        IG  = cv2.imread(fp, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        gt  = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        IG8 = IG.astype(np.uint8)

        BG_lib = alpha * IG + (1 - alpha) * BG_lib

        bg = (prev_mask == 0)
        BG_cons[bg] = alpha * IG[bg] + (1 - alpha) * BG_cons[bg]

        BG_lib8  = np.clip(BG_lib,  0, 255).astype(np.uint8)
        BG_cons8 = np.clip(BG_cons, 0, 255).astype(np.uint8)

        _, mask_lib = cv2.threshold(cv2.absdiff(IG8, BG_lib8), THRESH, 255, cv2.THRESH_BINARY)
        mask_lib = postprocess(mask_lib)

        _, mask_cons = cv2.threshold(cv2.absdiff(IG8, BG_cons8), THRESH, 255, cv2.THRESH_BINARY)
        mask_cons = postprocess(mask_cons)

        if r0 <= i+1 <= r1:
            scores_lib.append(compute_f1(mask_lib, gt))
            scores_cons.append(compute_f1(mask_cons, gt))

        if i+1 == snap_i:
            snap_lib  = (BG_lib8,  mask_lib)
            snap_cons = (BG_cons8, mask_cons)

        _, prev_mask = cv2.threshold(cv2.absdiff(IG8, BG_cons8), THRESH, 255, cv2.THRESH_BINARY)

    return round(np.mean(scores_lib), 4), round(np.mean(scores_cons), 4), snap_lib, snap_cons

res_cons = {s: run_conservative(s) for s in seqs}

print(f'{"":12} {"liberalna":>10} {"konserwatywna":>14}')
for s in seqs:
    fl, fc, _, _ = res_cons[s]
    print(f'{s:<12} {fl:>10.4f} {fc:>14.4f}')\
"""))

cells.append(code("c33b", """\
fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for row, s in enumerate(seqs):
    fl, fc, snap_l, snap_c = res_cons[s]
    bg_l, mask_l = snap_l
    bg_c, mask_c = snap_c
    axes[row][0].imshow(bg_l,   cmap='gray'); axes[row][0].set_title(f'{s} tlo lib')
    axes[row][1].imshow(mask_l, cmap='gray'); axes[row][1].set_title(f'maska lib F1={fl}')
    axes[row][2].imshow(bg_c,   cmap='gray'); axes[row][2].set_title('tlo cons')
    axes[row][3].imshow(mask_c, cmap='gray'); axes[row][3].set_title(f'maska cons F1={fc}')
    for ax in axes[row]: ax.axis('off')
plt.tight_layout()
plt.show()\
"""))

# ── 3.4 ──────────────────────────────────────────────────────────────────────
cells.append(md("m34", "## Ćwiczenie 3.4 – MOG2"))

cells.append(code("c34", """\
def run_mog2(seq, history=500, varThreshold=16, detectShadows=False, learningRate=-1):
    frames, gts = get_files(seq)
    r0, r1  = roi[seq]
    snap_i  = snap_at[seq]
    mog     = cv2.createBackgroundSubtractorMOG2(history=history,
                  varThreshold=varThreshold, detectShadows=detectShadows)
    scores  = []
    snap    = None

    for i, (fp, gp) in enumerate(zip(frames, gts)):
        I    = cv2.imread(fp)
        mask = mog.apply(I, learningRate=learningRate)
        mask[mask == 127] = 0
        mask = postprocess(mask)
        gt   = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        if r0 <= i+1 <= r1:
            scores.append(compute_f1(mask, gt))
        if i+1 == snap_i:
            snap = mask.copy()

    return round(np.mean(scores), 4), snap

res_mog2 = {s: run_mog2(s) for s in seqs}

print('history=500, varThreshold=16, detectShadows=False')
for s in seqs:
    print(f'  {s:<12} F1={res_mog2[s][0]}')

print()
for label, kw in [('history=200',        dict(history=200)),
                  ('varThreshold=8',      dict(varThreshold=8)),
                  ('varThreshold=32',     dict(varThreshold=32)),
                  ('detectShadows=True',  dict(detectShadows=True)),
                  ('learningRate=0.005',  dict(learningRate=0.005))]:
    f1s = [run_mog2(s, **kw)[0] for s in seqs]
    print(f'  {label:<22}', '  '.join(f'{s}: {v:.4f}' for s, v in zip(seqs, f1s)))\
"""))

cells.append(code("c34b", """\
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, s in zip(axes, seqs):
    ax.imshow(res_mog2[s][1], cmap='gray')
    ax.set_title(f'MOG2 – {s}')
    ax.axis('off')
plt.tight_layout()
plt.show()\
"""))

# ── 3.5 ──────────────────────────────────────────────────────────────────────
cells.append(md("m35", "## Ćwiczenie 3.5 – KNN"))

cells.append(code("c35", """\
def run_knn(seq, history=500, dist2Threshold=400, detectShadows=False):
    frames, gts = get_files(seq)
    r0, r1  = roi[seq]
    snap_i  = snap_at[seq]
    knn     = cv2.createBackgroundSubtractorKNN(history=history,
                  dist2Threshold=dist2Threshold, detectShadows=detectShadows)
    scores  = []
    snap    = None

    for i, (fp, gp) in enumerate(zip(frames, gts)):
        I    = cv2.imread(fp)
        mask = knn.apply(I)
        mask[mask == 127] = 0
        mask = postprocess(mask)
        gt   = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        if r0 <= i+1 <= r1:
            scores.append(compute_f1(mask, gt))
        if i+1 == snap_i:
            snap = mask.copy()

    return round(np.mean(scores), 4), snap

res_knn = {s: run_knn(s) for s in seqs}

for s in seqs:
    print(f'{s:<12} F1={res_knn[s][0]}')

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, s in zip(axes, seqs):
    ax.imshow(res_knn[s][1], cmap='gray')
    ax.set_title(f'KNN – {s}')
    ax.axis('off')
plt.tight_layout()
plt.show()\
"""))

# ── podsumowanie ──────────────────────────────────────────────────────────────
cells.append(md("m_sum", "## Podsumowanie"))

cells.append(code("c_sum", """\
methods = [
    ('Bufor mean',   [res_buf[s][0]  for s in seqs]),
    ('Bufor median', [res_buf[s][1]  for s in seqs]),
    ('SD mean',      [res_sd[s][0]   for s in seqs]),
    ('SD median',    [res_sd[s][1]   for s in seqs]),
    ('SD mean cons', [res_cons[s][1] for s in seqs]),
    ('MOG2',         [res_mog2[s][0] for s in seqs]),
    ('KNN',          [res_knn[s][0]  for s in seqs]),
]

print(f'{"metoda":<16}', '  '.join(f'{s:>12}' for s in seqs))
print('-' * 56)
for name, f1s in methods:
    print(f'{name:<16}', '  '.join(f'{v:>12.4f}' for v in f1s))\
"""))

# ── zapis ─────────────────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"}
    },
    "cells": cells
}

with open('notebook.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

import json as j2, ast
ok = True
for c in j2.load(open('notebook.ipynb'))['cells']:
    if c['cell_type'] == 'code':
        try: ast.parse(''.join(c['source']))
        except SyntaxError as e: print(f'ERROR {c["id"]}: {e}'); ok = False
print('OK' if ok else 'ERRORS')
