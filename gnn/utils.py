"""
gnn/utils.py
============
Plotting and diagnostic utilities for the GNN MC-tuning workflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Training curve
# ---------------------------------------------------------------------------

def plot_training_curves(
    train_losses : list[float],
    val_losses   : list[float],
    output       : str | Path = "plots/training_curve.pdf",
) -> None:
    """Plot train and validation loss curves."""
    import matplotlib.pyplot as plt

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, label="train MSE")
    ax.plot(epochs, val_losses,   label="val MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title("Training curves")
    ax.legend()
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved training curves → {output}")


# ---------------------------------------------------------------------------
# Prediction scatter
# ---------------------------------------------------------------------------

def plot_pred_vs_true(
    preds  : np.ndarray,
    labels : np.ndarray,
    output : str | Path = "plots/pred_vs_true.pdf",
    title  : str = "GNN chi2 prediction",
) -> None:
    """Scatter plot of predicted vs. true chi2."""
    import matplotlib.pyplot as plt

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(labels, preds, s=4, alpha=0.3, rasterized=True)

    lo = min(labels.min(), preds.min()) * 0.95
    hi = max(labels.max(), preds.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="ideal")

    rmse = float(np.sqrt(np.mean((preds - labels) ** 2)))
    ax.set_xlabel("True chi2")
    ax.set_ylabel("Predicted chi2")
    ax.set_title(f"{title}  (RMSE={rmse:.4f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved scatter plot → {output}")


# ---------------------------------------------------------------------------
# Parameter correlation (pairplot of 6D param space with chi2 colour)
# ---------------------------------------------------------------------------

def plot_param_chi2_pairplot(
    param_matrix : np.ndarray,    # [n_samples, n_params]
    chi2_vector  : np.ndarray,    # [n_samples]
    param_names  : list[str],
    output       : str | Path = "plots/param_pairplot.pdf",
) -> None:
    """Pairplot of PYTHIA8 parameters coloured by chi2."""
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    n = len(param_names)
    Path(output).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(n, n, figsize=(3 * n, 3 * n))
    norm  = plt.Normalize(chi2_vector.min(), chi2_vector.max())
    cmap  = cm.viridis

    for i in range(n):
        for j in range(n):
            ax = axes[i][j]
            if i == j:
                ax.hist(param_matrix[:, i], bins=20, color="steelblue")
                ax.set_xlabel(param_names[i], fontsize=7)
            else:
                sc = ax.scatter(
                    param_matrix[:, j], param_matrix[:, i],
                    c=chi2_vector, cmap=cmap, norm=norm, s=40
                )
                ax.set_xlabel(param_names[j], fontsize=7)
                ax.set_ylabel(param_names[i], fontsize=7)
            ax.tick_params(labelsize=6)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label="chi2 / ndof", fraction=0.02, pad=0.02)
    fig.suptitle("Parameter space coloured by chi2", y=1.01)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"Saved pairplot → {output}")


# ---------------------------------------------------------------------------
# Event-level muon kinematics inspection
# ---------------------------------------------------------------------------

def plot_muon_kinematics(
    hdf5_paths : list[str | Path],
    labels     : Optional[list[str]] = None,
    output     : str | Path = "plots/muon_kinematics.pdf",
) -> None:
    """
    Overlay pT, η, φ distributions for muons across several HDF5 samples.
    """
    import matplotlib.pyplot as plt
    import h5py

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    labels = labels or [Path(p).stem for p in hdf5_paths]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    bins = {"pT": np.linspace(0, 200, 50), "eta": np.linspace(-3, 3, 50),
            "phi": np.linspace(-np.pi, np.pi, 50)}

    for path, label in zip(hdf5_paths, labels):
        with h5py.File(path, "r") as hf:
            n = int(hf["n_events"][()])
            px_all, py_all, pz_all = [], [], []
            for i in range(n):
                g = hf[f"event_{i}"]
                px_all.extend(g["px"][:].tolist())
                py_all.extend(g["py"][:].tolist())
                pz_all.extend(g["pz"][:].tolist())

        px = np.array(px_all)
        py = np.array(py_all)
        pz = np.array(pz_all)
        pT  = np.sqrt(px**2 + py**2)
        eta = np.arcsinh(pz / np.clip(pT, 1e-6, None))
        phi = np.arctan2(py, px)

        kw = dict(histtype="step", density=True, lw=1.5, label=label)
        axes[0].hist(pT,  bins=bins["pT"],  **kw)
        axes[1].hist(eta, bins=bins["eta"], **kw)
        axes[2].hist(phi, bins=bins["phi"], **kw)

    axes[0].set_xlabel(r"$p_T$ [GeV]"); axes[0].set_ylabel("a.u.")
    axes[1].set_xlabel(r"$\eta$")
    axes[2].set_xlabel(r"$\phi$")
    for ax in axes:
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig.suptitle("Muon kinematics per sample")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Saved kinematics plot → {output}")
