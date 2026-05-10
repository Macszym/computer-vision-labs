# Computer Vision Labs

Lab exercises from the **Zaawansowane Algorytmy Wizyjne** (Advanced Vision Algorithms) course at AGH University of Kraków.

Six labs implementing classical and modern computer vision techniques — feature detection, background segmentation, optical flow, and object tracking.

## Topics covered

| # | Topic |
|---|---|
| **lab01** | Image basics, feature detection, colour spaces |
| **lab02** | Video frame processing |
| **lab03** | Background / foreground segmentation — ViBe and BSUV-Net |
| **lab06** | Feature point detection and matching — SIFT, SURF |
| **lab07** | Optical flow — dense and sparse methods, Lucas-Kanade, Farneback, multi-scale pyramids |
| **lab08** | Object tracking — Discriminative Correlation Filters (MOSSE) and Siamese networks (SiamFC) |

## How to run

The repo uses [`uv`](https://docs.astral.sh/uv/) for dependency management.

```bash
uv sync
cd labNN
jupyter notebook
```

Each lab is a Jupyter notebook with inline narrative, code, and visualizations.

## Stack

`python` · `opencv-python` · `scikit-image` · `scipy` · `numpy` · `matplotlib` · `jupyter`. uv-managed environment.

## A note

This is coursework — lab notebooks following course tasks. Course-provided datasets (input videos, tracking sequences) and pretrained model weights (e.g., BSUV-Net `.mdl`) are not committed; obtain them separately if you want to re-run the labs end-to-end.
