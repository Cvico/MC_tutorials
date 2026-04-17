"""
gnn/optimize.py
===============
Find the PYTHIA8 parameter configuration that minimises chi2 using the
trained GNN as a surrogate.

Strategy
--------
The GNN was trained to predict chi2 from event-level muon kinematics.
After training we emply **GP surrogate** (fast, no new events needed) to 
evaluate the GNN on the *test* events from each training sample to get
per-sample mean predicted chi2.  Fit a Gaussian Process (GP) regressor
in the 6-dimensional PYTHIA8 parameter space using these mean predictions
as targets. Optimise the GP surrogate with ``scipy.optimize.differential_evolution``.
"""

from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from gnn.config import SAMPLES, PARAM_NAMES, PARAM_BOUNDS, TRAIN_CFG
from gnn.dataset import MuonGraphDataset
from gnn.model import MuonChiModel
from gnn.train import load_checkpoint, stratified_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Load trained model
# ---------------------------------------------------------------------------
def load_model(checkpoint_path: Path, device: torch.device) -> tuple[MuonChiModel, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg  = ckpt.get("cfg", TRAIN_CFG)
    model = MuonChiModel(
        hidden_dim    = cfg.get("hidden_dim",    TRAIN_CFG["hidden_dim"]),
        num_edge_conv = cfg.get("num_edge_conv", TRAIN_CFG["num_edge_conv"]),
        dropout       = 0.0,   # disable dropout at inference
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    log.info(f"Loaded model from {checkpoint_path}  (epoch {ckpt.get('epoch', '?')}, "
             f"val_loss={ckpt.get('val_loss', float('nan')):.4f})")
    return model, cfg


# ---------------------------------------------------------------------------
# Predict mean chi2 for each sample
# ---------------------------------------------------------------------------
def mean_chi2_predictions(
    model   : MuonChiModel,
    loader  : DataLoader,
    device  : torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    preds  : float32 array [N]  – per-event GNN predictions
    labels : float32 array [N]  – true chi2 labels
    """
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            p = model(batch).detach().cpu().numpy()
            l = batch.y.view(-1).detach().cpu().numpy()
            all_preds.append(p)
            all_labels.append(l)
    return np.concatenate(all_preds), np.concatenate(all_labels)


# ---------------------------------------------------------------------------
#  GP surrogate in parameter space
# ---------------------------------------------------------------------------
def gp_surrogate_optimise(
    param_matrix : np.ndarray,   # [n_samples, n_params]  – known parameter points
    chi2_vector  : np.ndarray,   # [n_samples]            – chi2 at those points
    bounds       : list[tuple],  # [(lo, hi)] per parameter
    n_restarts   : int = 5,
    seed         : int = 42,
) -> dict:
    """
    Fit a Gaussian Process regressor in PYTHIA8 parameter space and minimise
    the posterior mean using differential evolution.
    """
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, ConstantKernel
        from sklearn.preprocessing import StandardScaler
        from scipy.optimize import differential_evolution
    except ImportError:
        log.error("scikit-learn and scipy are required for GP optimisation. "
                  "Install with: pip install scikit-learn scipy")
        raise

    # Normalise inputs to [0, 1]
    scaler = StandardScaler()
    X      = scaler.fit_transform(param_matrix)
    y      = chi2_vector.copy()

    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5)
    gp     = GaussianProcessRegressor(
        kernel             = kernel,
        alpha              = 1e-4,
        n_restarts_optimizer = n_restarts,
        random_state       = seed,
    )
    gp.fit(X, y)
    log.info(f"GP kernel: {gp.kernel_}")

    # Objective in scaled space
    lo_scaled = scaler.transform(np.array([[b[0] for b in bounds]]))
    hi_scaled = scaler.transform(np.array([[b[1] for b in bounds]]))
    scaled_bounds = list(zip(lo_scaled[0].tolist(), hi_scaled[0].tolist()))

    def objective(x_scaled):
        return float(gp.predict(x_scaled.reshape(1, -1))[0])

    result = differential_evolution(
        objective, scaled_bounds, seed=seed, maxiter=1000, tol=1e-6, polish=True
    )

    optimal_scaled = result.x
    optimal_raw    = scaler.inverse_transform(optimal_scaled.reshape(1, -1))[0]

    # Clip to physical bounds
    optimal_raw = np.clip(optimal_raw,
                          [b[0] for b in bounds],
                          [b[1] for b in bounds])

    return {
        "optimal_params"  : dict(zip(PARAM_NAMES, optimal_raw.tolist())),
        "predicted_chi2"  : result.fun,
        "convergence"     : result.success,
        "message"         : result.message,
    }


# ---------------------------------------------------------------------------
# Main optimisation routine
# ---------------------------------------------------------------------------

def optimise(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, cfg = load_model(Path(args.checkpoint), device)

    # ---- Collect (params, chi2) data points from training samples ----
    ready = [s for s in SAMPLES if s["chi2"] is not None]

    if args.method == "gp" and len(ready) < 3:
        log.warning(
            f"Only {len(ready)} samples have chi2 values. "
            "GP surrogate needs at least 3-5 points for reliable interpolation."
        )

    # Build parameter matrix
    param_matrix = np.array(
        [[s["params"][p] for p in PARAM_NAMES] for s in ready],
        dtype=np.float64,
    )
    chi2_vector = np.array([s["chi2"] for s in ready], dtype=np.float64)

    log.info("\nKnown parameter points:")
    log.info(f"  {'Name':>10}  {'True chi2':>10}")
    for s in ready:
        log.info(f"  {s['name']:>10}  {s['chi2']:>10.4f}")

    # ---- Optional: refine chi2 estimates using GNN predictions on test events ----
    if any(Path(s["hdf5"]).exists() for s in ready):
        log.info("\nRefining chi2 estimates with GNN predictions on held-out events...")
        refined_chi2 = []
        for s in ready:
            p = Path(s["hdf5"])
            if not p.exists():
                refined_chi2.append(s["chi2"])
                log.warning(f"  {s['name']}: HDF5 not found, using true chi2")
                continue
            ds = MuonGraphDataset([p])
            loader = DataLoader(ds, batch_size=cfg.get("batch_size", 64),
                                shuffle=False, num_workers=0)
            preds, _ = mean_chi2_predictions(model, loader, device)
            mean_p = float(preds.mean())
            log.info(f"  {s['name']:>12}: true={s['chi2']:.4f}  GNN_mean={mean_p:.4f}")
            refined_chi2.append(mean_p)
        chi2_vector_gnn = np.array(refined_chi2, dtype=np.float64)
    else:
        log.info("HDF5 files not found – using true chi2 values for GP fitting.")
        chi2_vector_gnn = chi2_vector

    # ---- Optimise ----
    bounds = [PARAM_BOUNDS[p] for p in PARAM_NAMES]

    if args.method == "gp":
        log.info("\nRunning GP surrogate optimisation...")
        result = gp_surrogate_optimise(
            param_matrix = param_matrix,
            chi2_vector  = chi2_vector_gnn,
            bounds       = bounds,
            seed         = cfg.get("seed", 42),
        )
    else:
        raise ValueError(f"Unknown method '{args.method}'. Supported: 'gp'")

    # ---- Report ----
    log.info("\n" + "=" * 60)
    log.info("OPTIMAL PYTHIA8 CONFIGURATION")
    log.info("=" * 60)
    for pname, pval in result["optimal_params"].items():
        log.info(f"  {pname:<45s} {pval:.6f}")
    log.info(f"\n  Predicted chi2 at optimum : {result['predicted_chi2']:.4f}")
    log.info(f"  Optimiser converged       : {result['convergence']}")
    log.info(f"  Message                   : {result['message']}")

    # ---- Save card ----
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump({
            "optimal_params" : result["optimal_params"],
            "predicted_chi2" : result["predicted_chi2"],
            "method"         : args.method,
            "checkpoint"     : str(args.checkpoint),
        }, fh, indent=2)
    log.info(f"\nOptimal configuration saved to {out}")

    # Print as PYTHIA8 cmnd snippet
    log.info("\n--- Drop-in PYTHIA8 cmnd snippet ---")
    for pname, pval in result["optimal_params"].items():
        log.info(f"{pname} = {pval:.6f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optimise PYTHIA8 params using trained GNN.")
    p.add_argument("--checkpoint", required=True,
                   help="Path to model checkpoint (.pt) from train.py.")
    p.add_argument("--method",     default="gp", choices=["gp"],
                   help="Surrogate optimisation method (default: gp).")
    p.add_argument("--output",     default="results/optimal_params.json",
                   help="Path to save the optimal parameter JSON.")
    p.add_argument("--ref-hdf5",   default=None,
                   help="HDF5 file with reference events for direct GNN evaluation.")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    optimise(args)


if __name__ == "__main__":
    main()
