#!/usr/bin/env python3
"""
Adaptive Semantic Communication for Heterogeneous Networks
in Adversarial Environments
===========================================================
Models a semantic communication system over heterogeneous
network paths (LEO satellite, terrestrial base station, hybrid)
under adversarial channel conditions (noise, jamming).

A deep semantic autoencoder extracts features at configurable
abstraction levels.  An optimiser selects the best level+path
to maximise semantic fidelity under bandwidth and latency
constraints.

Courses: see block at end of file.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter, sobel
from scipy.signal import convolve2d
import os, json, itertools, copy
from collections import defaultdict

matplotlib.rcParams.update({
    'font.family': 'serif', 'font.size': 10,
    'axes.labelsize': 11, 'legend.fontsize': 9,
    'figure.dpi': 150,
})

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
rng = np.random.default_rng(SEED)

# ====================================================================
#  CONSTANTS
# ====================================================================
N_IMAGES = 200
IMG_SIZE = 32
PATCH_SIZE = 8
N_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

# Abstraction levels: (description, n_features, bandwidth_ratio)
ABSTRACTION_LEVELS = {
    0: ('Raw pixels',       PATCH_SIZE**2, 1.00),   # no compression
    1: ('Edge features',    PATCH_SIZE**2 // 2, 0.50),  # sobel/HOG
    2: ('Semantic latent',  PATCH_SIZE,     0.125),     # deep embedding
    3: ('Class label',      1,              0.016),     # symbolic
}

# Network paths: (name, snr_db, jamming_prob, latency_ms, bandwidth_mbps)
NETWORK_PATHS = {
    'terrestrial': {'snr': 25, 'jam_prob': 0.05, 'lat': 5,  'bw': 100},
    'leo_sat':     {'snr': 15, 'jam_prob': 0.20, 'lat': 30, 'bw': 20},
    'hybrid':      {'snr': 20, 'jam_prob': 0.10, 'lat': 15, 'bw': 50},
}

# Adversarial jamming: pulse amplitude relative to signal
JAM_AMPLITUDE = 2.0

# Semantic similarity weights
W_SSIM = 0.6   # weight on structural similarity
W_BW   = 0.3   # weight on bandwidth efficiency
W_LAT  = 0.1   # weight on latency

# ====================================================================
#  SEMANTIC AUTOENCODER
# ====================================================================

class SemanticAutoencoder:
    """Learns a semantic embedding space from synthetic image patches.

    The encoder maps patches to a latent space with dimension controlled
    by the abstraction level.  The decoder reconstructs from latent codes.
    Uses PCA-like decomposition (empirical covariance) for simplicity.
    """
    def __init__(self, patch_size=PATCH_SIZE):
        self.P = patch_size
        self.basis = {}       # level -> (mean, components)
        self.fitted = False

    def _patches(self, images):
        """Extract all patches from all images."""
        n = images.shape[0]
        patches = []
        for i in range(n):
            for y in range(0, IMG_SIZE, self.P):
                for x in range(0, IMG_SIZE, self.P):
                    patches.append(images[i, y:y+self.P, x:x+self.P].ravel())
        return np.array(patches)

    def _edge_features(self, patch_flat):
        """Compute edge-energy features from a patch."""
        p = patch_flat.reshape(self.P, self.P)
        gx = sobel(p, axis=0)
        gy = sobel(p, axis=1)
        mag = np.sqrt(gx**2 + gy**2)
        return mag.ravel()

    def fit(self, images):
        """Learn basis at each abstraction level."""
        patches = self._patches(images)
        n_patches = len(patches)
        print(f"  Fitting autoencoder on {n_patches} patches...")

        # Level 0: raw pixels (identity)
        mean0 = np.mean(patches, axis=0)
        self.basis[0] = {'mean': mean0}

        # Level 1: edge features + PCA down to P^2/2
        edges = np.array([self._edge_features(p) for p in patches])
        mean1 = np.mean(edges, axis=0)
        edges_centered = edges - mean1
        cov1 = edges_centered.T @ edges_centered / (n_patches - 1)
        eigvals1, eigvecs1 = np.linalg.eigh(cov1)
        n1 = self.P**2 // 2
        idx1 = np.argsort(eigvals1)[::-1][:n1]
        self.basis[1] = {'mean': mean1, 'components': eigvecs1[:, idx1]}

        # Level 2: semantic latent (PCA down to P dims)
        mean2 = np.mean(patches, axis=0)
        centered2 = patches - mean2
        cov2 = centered2.T @ centered2 / (n_patches - 1)
        eigvals2, eigvecs2 = np.linalg.eigh(cov2)
        n2 = self.P  # P-dim latent
        idx2 = np.argsort(eigvals2)[::-1][:n2]
        self.basis[2] = {'mean': mean2, 'components': eigvecs2[:, idx2]}

        # Level 3: class label (requires labels — stub: mean pixel)
        self.basis[3] = {'mean': np.mean(patches)}

        self.fitted = True
        return self

    def encode(self, patch_flat, level):
        """Encode a patch at given abstraction level."""
        if not self.fitted:
            raise RuntimeError("Autoencoder not fitted")
        b = self.basis[level]
        if level == 0:
            return patch_flat - b['mean']
        elif level == 1:
            edges = self._edge_features(patch_flat)
            return (edges - b['mean']) @ b['components']
        elif level == 2:
            return (patch_flat - b['mean']) @ b['components']
        elif level == 3:
            return np.array([np.mean(patch_flat) - b['mean']])
        raise ValueError(f"Unknown level {level}")

    def decode(self, code, level):
        """Reconstruct a patch from its latent code."""
        if not self.fitted:
            raise RuntimeError("Autoencoder not fitted")
        b = self.basis[level]
        if level == 0:
            return code + b['mean']
        elif level == 1:
            # Decode edges, then approximate reconstruction
            edges_recon = code @ b['components'].T + b['mean']
            # Crude invert: use edge magnitude as pixel energy
            return edges_recon
        elif level == 2:
            return code @ b['components'].T + b['mean']
        elif level == 3:
            return np.full(self.P**2, code[0] + b['mean'])
        raise ValueError(f"Unknown level {level}")

    def compress_ratio(self, level):
        return ABSTRACTION_LEVELS[level][2]

# ====================================================================
#  CHANNEL MODEL
# ====================================================================

class Channel:
    """Heterogeneous network path with noise, jamming, and delay."""
    def __init__(self, path_name, params):
        self.name = path_name
        self.snr_db = params['snr']
        self.jam_prob = params['jam_prob']
        self.latency = params['lat']
        self.bandwidth = params['bw']

    def transmit(self, signal, is_jamming=False):
        """Apply channel effects: AWGN + optional pulse jamming."""
        # AWGN
        snr_linear = 10**(self.snr_db / 10)
        sig_power = np.mean(signal**2)
        noise_power = sig_power / snr_linear + 1e-30
        noise = np.sqrt(noise_power) * rng.normal(size=signal.shape)
        received = signal + noise

        # Pulse jamming
        if is_jamming and rng.random() < self.jam_prob:
            jam_power = sig_power * JAM_AMPLITUDE
            jam = np.sqrt(jam_power) * rng.normal(size=signal.shape)
            received += jam

        return received

# ====================================================================
#  SEMANTIC SIMILARITY METRICS
# ====================================================================

def ssim(orig, recon):
    """Structural Similarity Index (simplified for 2D arrays)."""
    if orig.ndim == 1:
        side = int(np.sqrt(len(orig)))
        orig = orig.reshape(side, side)
        recon = recon.reshape(side, side)
    mu_x = np.mean(orig); mu_y = np.mean(recon)
    sigma_x = np.std(orig); sigma_y = np.std(recon)
    sigma_xy = np.mean((orig - mu_x) * (recon - mu_y))
    C1, C2 = 1e-4, 1e-4
    num = (2*mu_x*mu_y + C1) * (2*sigma_xy + C2)
    den = (mu_x**2 + mu_y**2 + C1) * (sigma_x**2 + sigma_y**2 + C2)
    return num / (den + 1e-10)

def psnr(orig, recon):
    mse = np.mean((orig - recon)**2) + 1e-10
    return 10 * np.log10(np.max(orig)**2 / mse)

def semantic_fidelity(orig_patches, recon_patches):
    """Average SSIM across all patches."""
    scores = [ssim(o, r) for o, r in zip(orig_patches, recon_patches)]
    return np.mean(scores)

# ====================================================================
#  SEMANTIC COMMUNICATION SYSTEM
# ====================================================================

class SemanticCommSystem:
    """End-to-end semantic communication with adaptive level selection."""
    def __init__(self, autoencoder, channels):
        self.ae = autoencoder
        self.channels = channels  # dict of name -> Channel

    def send_image(self, image, level, channel_name, is_jamming=False):
        """Transmit an image over a channel using semantic encoding."""
        ch = self.channels[channel_name]
        h, w = image.shape
        P = self.ae.P
        patches = []
        codes = []
        for y in range(0, h, P):
            for x in range(0, w, P):
                patch = image[y:y+P, x:x+P].ravel()
                patches.append(patch)
                code = self.ae.encode(patch, level)
                codes.append(code)

        # Serialize: all codes concatenated
        if len(codes) == 0:
            return np.zeros_like(image), 0

        tx_signal = np.concatenate(codes)

        # Channel
        rx_signal = ch.transmit(tx_signal, is_jamming)

        # Parse and decode
        recon_patches = []
        idx = 0
        for patch_orig in patches:
            n_feat = ABSTRACTION_LEVELS[level][1]
            code = rx_signal[idx:idx+n_feat]
            recon = self.ae.decode(code, level)
            recon_patches.append(recon)
            idx += n_feat

        # Reconstruct image
        recon_img = np.zeros_like(image)
        pi = 0
        for y in range(0, h, P):
            for x in range(0, w, P):
                recon_img[y:y+P, x:x+P] = recon_patches[pi].reshape(P, P)
                pi += 1

        # Metrics
        fid = semantic_fidelity(patches, recon_patches)
        bw_eff = ABSTRACTION_LEVELS[level][2]
        total_bits = len(tx_signal) * 32  # float32

        return recon_img, fid, bw_eff, total_bits, ch.latency

    def adaptive_select(self, image, channel_name, is_jamming=False):
        """Select best abstraction level for given channel conditions."""
        best_level = 0
        best_score = -float('inf')

        for level in sorted(ABSTRACTION_LEVELS.keys()):
            recon, fid, bw, bits, lat = self.send_image(
                image, level, channel_name, is_jamming)

            # Normalise metrics
            fid_norm = fid  # already in [0,1]
            bw_norm = 1.0 - bw  # lower bw is better
            lat_norm = 1.0 - lat / 50.0  # lower latency is better, norm to [0,1]

            score = W_SSIM * fid_norm + W_BW * bw_norm + W_LAT * lat_norm
            if score > best_score:
                best_score = score
                best_level = level

        return best_level, best_score

# ====================================================================
#  SYNTHETIC DATASET
# ====================================================================

def _raster_line(y0, x0, y1, x1, size):
    """Bresenham line rasterisation (no external deps)."""
    points = set()
    dx = abs(x1 - x0); dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    for _ in range(dx + dy + 1):
        if 0 <= x < size and 0 <= y < size:
            points.add((y, x))
        e2 = 2 * err
        if e2 > -dy:
            err -= dy; x += sx
        if e2 < dx:
            err += dx; y += sy
    return points

def generate_synthetic_images(n=N_IMAGES, size=IMG_SIZE, seed=SEED):
    """Generate synthetic images with edges, gradients, and textures."""
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        img = np.zeros((size, size))
        # Background gradient
        img += np.linspace(0, 0.3, size)[None, :]
        img += np.linspace(0, 0.2, size)[:, None]

        # Random circles
        for _ in range(rng.integers(2, 6)):
            cx = rng.integers(0, size)
            cy = rng.integers(0, size)
            rad = rng.integers(2, size//4)
            val = rng.uniform(0.3, 1.0)
            y, x = np.ogrid[:size, :size]
            mask = (x - cx)**2 + (y - cy)**2 < rad**2
            if rng.random() < 0.5:
                img[mask] = val
            else:
                img[mask] = np.clip(img[mask] * val, 0, 1)

        # Random lines (using Bresenham)
        for _ in range(rng.integers(1, 4)):
            y0 = rng.integers(0, size); y1 = rng.integers(0, size)
            x0 = rng.integers(0, size); x1 = rng.integers(0, size)
            val = rng.uniform(0.5, 1.0)
            pts = _raster_line(y0, x0, y1, x1, size)
            for py, px in pts:
                img[py, px] = val

        # Blur
        img = gaussian_filter(img, sigma=0.5)
        img = np.clip(img, 0, 1)
        images.append(img)

    return np.array(images)

# ====================================================================
#  SIMULATION
# ====================================================================

def run_trials(ae, channels, images, n_trials=50):
    """Run semantic communication trials across levels and channels."""
    results = []
    channel_names = list(channels.keys())
    levels = sorted(ABSTRACTION_LEVELS.keys())

    for ti in range(n_trials):
        img = images[ti % len(images)]
        sys = SemanticCommSystem(ae, channels)

        for ch_name in channel_names:
            for level in levels:
                for jam in [False, True]:
                    recon, fid, bw, bits, lat = sys.send_image(
                        img, level, ch_name, is_jamming=jam)
                    results.append({
                        'trial': ti,
                        'channel': ch_name,
                        'level': level,
                        'jamming': jam,
                        'fidelity': float(fid),
                        'bandwidth_ratio': float(bw),
                        'total_bits': int(bits),
                        'latency_ms': float(lat),
                    })

        # Adaptive selection (no-jamming case for comparison)
        for ch_name in channel_names:
            sel_level, score = sys.adaptive_select(img, ch_name, is_jamming=False)
            results.append({
                'trial': ti,
                'channel': ch_name,
                'level': -1,  # marker for adaptive
                'jamming': False,
                'selected_level': int(sel_level),
                'adaptive_score': float(score),
            })

        if (ti + 1) % 10 == 0:
            print(f"  Trial {ti+1}/{n_trials}")

    return results

def monte_carlo(ae, channels, images, n_trials=30):
    """Aggregated Monte Carlo across trials."""
    all_res = defaultdict(list)
    raw = run_trials(ae, channels, images, n_trials)

    for r in raw:
        key = (r['channel'], r['level'], r['jamming'])
        all_res[key].append(r)

    agg = {}
    for key, vals in all_res.items():
        ch, lv, jam = key
        fids = [v['fidelity'] for v in vals if 'fidelity' in v]
        agg[key] = {
            'mean_fidelity': np.mean(fids) if fids else 0,
            'std_fidelity': np.std(fids) if fids else 0,
            'n': len(vals),
        }

    # Adaptive results
    adaptive = [r for r in raw if r['level'] == -1]
    for ad in adaptive:
        k = (ad['channel'], 'adaptive', ad['jamming'])
        if k not in agg:
            agg[k] = {'levels': [], 'scores': []}
        agg[k]['levels'].append(ad['selected_level'])
        agg[k]['scores'].append(ad['adaptive_score'])

    return agg, raw

# ====================================================================
#  PLOTS
# ====================================================================

def plot_semantic_examples(ae, images, channels):
    """Show original vs reconstructed at different levels."""
    fig, axes = plt.subplots(3, 5, figsize=(12, 7))
    img = images[0]
    sys = SemanticCommSystem(ae, channels)
    ch_name = 'terrestrial'

    # Original
    axes[0,0].imshow(img, cmap='gray', vmin=0, vmax=1)
    axes[0,0].set_title('Original'); axes[0,0].axis('off')

    for li, level in enumerate(sorted(ABSTRACTION_LEVELS.keys())):
        recon, fid, bw, bits, lat = sys.send_image(img, level, ch_name)
        axes[0, li+1].imshow(recon, cmap='gray', vmin=0, vmax=1)
        axes[0, li+1].set_title(f'L{level}: SSIM={fid:.3f}')
        axes[0, li+1].axis('off')

    # With jamming
    img2 = images[1]
    for li, level in enumerate(sorted(ABSTRACTION_LEVELS.keys())):
        recon, fid, bw, bits, lat = sys.send_image(img2, level, ch_name, True)
        axes[1, li].imshow(img2, cmap='gray', vmin=0, vmax=1)
        axes[1, li].set_title('Original' if li==0 else '')
        axes[1, li].axis('off')
        axes[2, li].imshow(recon, cmap='gray', vmin=0, vmax=1)
        axes[2, li].set_title(f'L{li}: SSIM={fid:.3f}')
        axes[2, li].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_semantic_examples.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_semantic_examples.png'), dpi=150)
    plt.close()
    print("  [examples] saved.")

def plot_fidelity_comparison(agg):
    """Bar chart: fidelity by level, channel, jamming."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    channels = ['terrestrial', 'leo_sat', 'hybrid']
    levels = sorted(ABSTRACTION_LEVELS.keys())
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(levels)))

    for ai, ch in enumerate(channels):
        ax = axes[ai]
        x = np.arange(len(levels))
        nojam = [agg.get((ch, lv, False), {}).get('mean_fidelity', 0) for lv in levels]
        jam   = [agg.get((ch, lv, True), {}).get('mean_fidelity', 0) for lv in levels]
        w = 0.35
        ax.bar(x - w/2, nojam, w, label='No jam', color='steelblue', alpha=0.8)
        ax.bar(x + w/2, jam, w, label='Jamming', color='coral', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f'L{l}' for l in levels])
        ax.set_title(ch)
        ax.set_ylabel('Semantic Fidelity (SSIM)')
        ax.grid(axis='y', alpha=0.3)
        if ai == 0: ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_fidelity_comparison.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_fidelity_comparison.png'), dpi=150)
    plt.close()
    print("  [fidelity] saved.")

def plot_adaptive_selection(agg):
    """Bar chart: adaptive level selection per channel."""
    fig, ax = plt.subplots(figsize=(7, 4))
    channels = ['terrestrial', 'leo_sat', 'hybrid']
    labels = []
    means = []
    stds = []
    for ch in channels:
        k = (ch, 'adaptive', False)
        if k in agg and agg[k]['scores']:
            labels.append(ch)
            means.append(np.mean(agg[k]['scores']))
            stds.append(np.std(agg[k]['scores']))

    ax.bar(labels, means, yerr=stds, color='seagreen', alpha=0.7, capsize=5)
    ax.set_ylabel('Adaptive Score'); ax.set_title('Adaptive Selection Performance')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_adaptive_scores.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_adaptive_scores.png'), dpi=150)
    plt.close()
    print("  [adaptive] saved.")

def plot_bandwidth_vs_fidelity(agg):
    """Scatter: bandwidth ratio vs fidelity for all level+channel combos."""
    fig, ax = plt.subplots(figsize=(7, 5))
    markers = {'terrestrial': 'o', 'leo_sat': 's', 'hybrid': '^'}
    for key, val in agg.items():
        ch, lv, jam = key
        if isinstance(lv, int) and lv >= 0:
            bw = ABSTRACTION_LEVELS[lv][2]
            fid = val['mean_fidelity']
            m = markers.get(ch, 'o')
            ax.scatter(bw, fid, marker=m, s=80,
                       label=f'{ch} L{lv}' if jam == False else '',
                       alpha=0.7 if not jam else 0.4,
                       color='steelblue' if not jam else 'coral')
    ax.set_xlabel('Bandwidth Ratio (compressed / raw)')
    ax.set_ylabel('Semantic Fidelity (SSIM)')
    ax.set_title('Bandwidth-Fidelity Trade-off')
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_bw_fidelity_tradeoff.pdf'))
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig_bw_fidelity_tradeoff.png'), dpi=150)
    plt.close()
    print("  [bw-fidelity] saved.")

# ====================================================================
#  MAIN
# ====================================================================
def main():
    print("="*65)
    print("  Adaptive Semantic Communication for Heterogeneous")
    print("  Networks in Adversarial Environments")
    print("="*65)

    # Generate dataset
    print("\n[Dataset]")
    images = generate_synthetic_images(N_IMAGES, IMG_SIZE, SEED)
    print(f"  Generated {len(images)} images of size {IMG_SIZE}x{IMG_SIZE}")

    # Train autoencoder
    print("\n[Autoencoder]")
    ae = SemanticAutoencoder(PATCH_SIZE)
    ae.fit(images)

    # Channel setup
    channels = {}
    for name, params in NETWORK_PATHS.items():
        channels[name] = Channel(name, params)
    print(f"  Channels: {', '.join(channels.keys())}")

    # Abstraction levels
    print(f"\n  Abstraction Levels:")
    for lv, (desc, nf, bw) in sorted(ABSTRACTION_LEVELS.items()):
        print(f"    L{lv}: {desc} ({nf} features, {bw*100:.1f}% bandwidth)")

    # Simulation
    print("\n[Simulation]")
    agg, raw = monte_carlo(ae, channels, images, n_trials=30)
    print(f"  Total data points: {len(raw)}")

    # Plots
    print("\n[Figures]")
    plot_semantic_examples(ae, images, channels)
    plot_fidelity_comparison(agg)
    plot_adaptive_selection(agg)
    plot_bandwidth_vs_fidelity(agg)

    # Summary table
    print(f"\n{'='*65}")
    print("  RESULTS SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Channel':<14} {'Level':<6} {'Jam':<6} {'Fidelity':<10} {'BW Ratio':<10}")
    print("  " + "-"*56)
    def sort_key(k):
        ch, lv, jam = k
        lv_num = lv if isinstance(lv, int) else 99
        return (ch, lv_num, jam)
    for key in sorted(agg.keys(), key=sort_key):
        ch, lv, jam = key
        if isinstance(lv, int) and lv >= 0:
            v = agg[key]
            print(f"  {ch:<14} {'L'+str(lv):<6} {str(jam):<6} "
                  f"{v['mean_fidelity']:<10.4f} "
                  f"{ABSTRACTION_LEVELS[lv][2]:<10.3f}")

    print(f"\n  Adaptive Selection:")
    for ch in ['terrestrial', 'leo_sat', 'hybrid']:
        k = (ch, 'adaptive', False)
        if k in agg:
            lvls = agg[k]['levels']
            scrs = agg[k]['scores']
            print(f"    {ch:<14}: mean_level={np.mean(lvls):.1f}, "
                  f"score={np.mean(scrs):.4f}")

    json.dump(raw, open(os.path.join(OUTPUT_DIR, 'metrics.json'), 'w'), indent=2)
    print(f"\n  Figures saved to {OUTPUT_DIR}/")
    print("  Done.")

if __name__ == '__main__':
    main()
