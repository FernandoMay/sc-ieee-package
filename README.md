# Adaptive Semantic Communication for Heterogeneous Networks in Adversarial Environments

**Semantic autoencoder with adaptive abstraction level selection over terrestrial, LEO satellite, and hybrid network paths under AWGN and pulse jamming.**

**Author:** Fernando May Fuentes (费尔南多)  
**Institution:** Beihang University (BUAA) — School of Information and Communication Engineering  
**Student ID:** LJ2502204  
**Email:** fmayf@buaa.edu.cn

## Overview

This repository investigates adaptive semantic communication over heterogeneous networks under adversarial conditions. A semantic autoencoder with four abstraction levels is evaluated over terrestrial, LEO satellite, and hybrid paths. An adaptive optimiser selects the best level+path combination to maximise semantic fidelity under bandwidth and latency constraints.

## Key Results

| Level | BW Ratio | Terrestrial SSIM | LEO SSIM | Hybrid SSIM |
|:-----:|:--------:|:----------------:|:--------:|:-----------:|
| L0 (raw) | 100% | 0.971 | 0.817 | 0.923 |
| L1 (edges) | 50% | 0.086 | 0.068 | 0.080 |
| **L2 (latent)** | **12.5%** | **0.812** | **0.685** | **0.774** |
| L3 (label) | 1.6% | 0.064 | 0.064 | 0.064 |

**L2 (semantic latent, 8 dims) provides the best trade-off: 8x bandwidth saving with only 10-15% fidelity loss.**

## Repository Structure

```
sc_ieee_package/
├── sc_simulator.py           # Python semantic comm simulator
├── sc_kernel.c               # C reference implementation
├── main.tex / main.pdf       # IEEE paper (English)
├── main-zh.tex / main-zh.pdf # IEEE paper (Chinese)
├── presentation.tex / .pdf   # Beamer slides (English)
├── presentation-zh.tex / .pdf# Beamer slides (Chinese)
├── README.md                 # This file
└── figures/                  # Generated figures
```

## How to Run

### Python Simulator
```bash
python sc_simulator.py
```

### C Reference Implementation
```bash
gcc -o sc_kernel sc_kernel.c -lm -O3
./sc_kernel
```

### LaTeX Compilation
```bash
xelatex main.tex && xelatex main.tex
xelatex presentation.tex
```

## Dependencies

- **Python 3.8+** with numpy, matplotlib, scipy
- **C compiler** (gcc/clang)
- **LaTeX distribution** with xelatex, IEEEtran, Beamer

## Methodology

### Semantic Autoencoder
- 4 abstraction levels: raw pixels (64d), edge features (32d), semantic latent (8d), symbolic label (1d)
- PCA-based encoding/decoding learned from 3,200 image patches

### Network Model
- Terrestrial: 25 dB SNR, 5% jamming prob, 5 ms latency
- LEO satellite: 15 dB SNR, 20% jamming prob, 30 ms latency
- Hybrid: 20 dB SNR, 10% jamming prob, 15 ms latency

### Adaptive Optimiser
- Utility = 0.6*SSIM + 0.3*(1-BW_ratio) + 0.1*(1-latency/50)
- Selects abstraction level and path to maximise utility

## References

1. H. Xie et al., "Deep learning enabled semantic communication systems," *IEEE Trans. Signal Process.*, 2021.
2. E. Bourtsoulatze et al., "Deep joint source-channel coding for wireless image transmission," *IEEE Trans. Cogn. Commun. Netw.*, 2019.
3. R. Poisel, *Modern Communications Jamming: Principles and Techniques*, Artech House, 2006.
4. F. Jiang et al., "Semantic communication: a new paradigm for 6G," *IEEE Wireless Commun.*, 2022.

## License

Academic use. Course project at Beihang University (BUAA).
