"""
gnn/train.py
============
Training script for the GNN chi2-regression model.

Quick start
-----------
After filling in chi2 values and HDF5 paths in gnn/config.py:

    python -m gnn.train

All hyper-parameters can be overridden on the command line; see --help.

What the script does
--------------------
1. Loads all training samples defined in gnn/config.py (those with chi2 != None).
2. Splits events into train / val / test sets (stratified by sample so that
   every chi2 value appears in each split).
3. Trains MuonChiModel with MSE loss + ReduceLROnPlateau scheduler.
4. Saves the best checkpoint (lowest val loss) to checkpoints/.
5. Prints a short test-set evaluation at the end.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from gnn.config import SAMPLES, TRAIN_CFG, PARAM_NAMES
from gnn.dataset import MuonGraphDataset
from gnn.model import MuonChiModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------

def stratified_split(
    graphs     : list[Data],
    val_frac   : float,
    test_frac  : float,
    seed       : int,
) -> tuple[list[Data], list[Data], list[Data]]:
    """
    Split graphs into train/val/test while keeping the fraction of events
    from each chi2 label roughly constant across splits.
    """
    rng = np.random.default_rng(seed)

    # Group indices by sample (unique y value)
    from collections import defaultdict
    groups: dict[float, list[int]] = defaultdict(list)
    for i, g in enumerate(graphs):
        chi2_key = round(float(g.y.item()), 6)
        groups[chi2_key].append(i)

    train_idx, val_idx, test_idx = [], [], []
    for indices in groups.values():
        arr = np.array(indices)
        rng.shuffle(arr)
        n      = len(arr)
        n_test = max(1, int(n * test_frac))
        n_val  = max(1, int(n * val_frac))
        test_idx .extend(arr[:n_test].tolist())
        val_idx  .extend(arr[n_test:n_test + n_val].tolist())
        train_idx.extend(arr[n_test + n_val:].tolist())

    def _select(idxs):
        return [graphs[i] for i in idxs]

    return _select(train_idx), _select(val_idx), _select(test_idx)


# ---------------------------------------------------------------------------
# One epoch helpers
# ---------------------------------------------------------------------------

def run_epoch(
    model      : MuonChiModel,
    loader     : DataLoader,
    optimizer  : torch.optim.Optimizer | None,
    device     : torch.device,
    criterion  : nn.Module,
) -> tuple[float, float]:
    """Run one pass; return (mean_loss, RMSE)."""
    training = optimizer is not None
    model.train(training)

    total_loss, total_sq_err, n = 0.0, 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        y_true = batch.y.view(-1)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            y_pred = model(batch)
            loss   = criterion(y_pred, y_true)

        if training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        bs = y_true.size(0)
        total_loss   += loss.item()   * bs
        total_sq_err += ((y_pred.detach() - y_true) ** 2).sum().item()
        n            += bs

    mean_loss = total_loss   / n
    rmse      = float(np.sqrt(total_sq_err / n))
    return mean_loss, rmse


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    model     : MuonChiModel,
    optimizer : torch.optim.Optimizer,
    epoch     : int,
    val_loss  : float,
    cfg       : dict,
    path      : Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch"     : epoch,
        "val_loss"  : val_loss,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "cfg"       : cfg,
    }, path)


def load_checkpoint(path: Path, model: MuonChiModel, optimizer=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt["epoch"], ckpt["val_loss"]


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: dict) -> MuonChiModel:
    """ Actually run the training loop. See main() for setup and CLI parsing. """
    set_seed( cfg["seed"] )

    # Invoke torch.cuda.manual_seed_all() even if no GPUs are currently available, 
    # to prevent errors when loading checkpoints that were saved with CUDA tensors.
    
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    log.info(f"Device: {device}")

    # ---- Load dataset ----
    ready_samples = [
        s for s in SAMPLES if s["chi2"] is not None
    ]

    if not ready_samples:
        sys.exit(
            "No samples with chi2 values in gnn/config.py. Run Rivet analysis first."
        )

    log.info(f"Loading {len(ready_samples)} sample(s)...")

    # Load the datasets
    dataset = MuonGraphDataset(
        hdf5_paths           = [ s["hdf5"] for s in ready_samples ],
        k_neighbours         = cfg["k_neighbours"],
        max_events_per_sample= cfg.get( "max_events_per_sample" ),
    )

    log.info( f"Total graphs: {len(dataset)}" )
    stats = dataset.chi2_stats()
    log.info(
        f"Chi2 stats: min={stats['min']:.3f}  max={stats['max']:.3f}  "
        f"mean={stats['mean']:.3f}  std={stats['std']:.3f}"
    )

    # ---- Split ----
    train_set, val_set, test_set = stratified_split(
        list(dataset),
        val_frac  = cfg["val_fraction"],
        test_frac = cfg["test_fraction"],
        seed      = cfg["seed"],
    )
    log.info(f"Split: train={len(train_set)}  val={len(val_set)}  test={len(test_set)}")

    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_set,  batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    # ---- Model ----
    model = MuonChiModel(
        hidden_dim    = cfg["hidden_dim"],
        num_edge_conv = cfg["num_edge_conv"],
        dropout       = cfg["dropout"],
    ).to(device)
    log.info(f"Model parameters: {MuonChiModel.num_parameters(model):,}")

    optimizer  = Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler  = ReduceLROnPlateau(optimizer, mode="min", patience=cfg["lr_scheduler_patience"],
                                   factor=0.5)#, verbose=True)
    criterion  = nn.MSELoss()

    ckpt_path  = Path(cfg["checkpoint_dir"]) / "best_model.pt"
    best_val   = float("inf")

    # ---- Training loop ----
    log.info("Starting training...")
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        train_loss, train_rmse = run_epoch(model, train_loader, optimizer, device, criterion)
        val_loss,   val_rmse   = run_epoch(model, val_loader,   None,      device, criterion)
        scheduler.step(val_loss)
        dt = time.time() - t0

        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, cfg, ckpt_path)
            flag = " <--- best"
        else:
            flag = ""

        if epoch % 10 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            log.info(
                f"Epoch {epoch:4d}/{cfg['epochs']}  "
                f"train_loss={train_loss:.4f}  train_RMSE={train_rmse:.4f}  "
                f"val_loss={val_loss:.4f}  val_RMSE={val_rmse:.4f}  "
                f"lr={lr_now:.2e}  ({dt:.1f}s){flag}"
            )

    # ---- Test evaluation ----
    log.info(f"\nLoading best checkpoint: {ckpt_path}")
    load_checkpoint(ckpt_path, model, device=device)

    test_loss, test_rmse = run_epoch(model, test_loader, None, device, criterion)
    log.info(f"Test  MSE={test_loss:.4f}  RMSE={test_rmse:.4f}")

    # ---- Per-sample summary ----
    log.info("\nPer-sample predictions on test set:")
    _per_sample_summary(model, test_loader, device)

    return model


def _per_sample_summary(model, loader, device):
    """Print predicted vs. true chi2 aggregated per sample."""
    from collections import defaultdict
    bins: dict[float, list[float]] = defaultdict(list)

    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch  = batch.to(device)
            preds  = model(batch).detach().cpu()
            labels = batch.y.view(-1).cpu()
            for p, l in zip(preds, labels):
                k = round(l.item(), 6)
                bins[k].append(p.item())

    log.info(f"  {'True chi2':>10}  {'Mean pred':>10}  {'Std pred':>10}  {'N events':>8}")
    for true_chi2, preds in sorted(bins.items()):
        log.info(
            f"  {true_chi2:>10.4f}  {np.mean(preds):>10.4f}  "
            f"{np.std(preds):>10.4f}  {len(preds):>8d}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train GNN chi2 regressor.")
    p.add_argument("--epochs",       type=int,   default=TRAIN_CFG["epochs"])
    p.add_argument("--batch-size",   type=int,   default=TRAIN_CFG["batch_size"])
    p.add_argument("--lr",           type=float, default=TRAIN_CFG["lr"])
    p.add_argument("--hidden-dim",   type=int,   default=TRAIN_CFG["hidden_dim"])
    p.add_argument("--num-edge-conv",type=int,   default=TRAIN_CFG["num_edge_conv"])
    p.add_argument("--dropout",      type=float, default=TRAIN_CFG["dropout"])
    p.add_argument("--seed",         type=int,   default=TRAIN_CFG["seed"])
    p.add_argument("--checkpoint-dir", default=TRAIN_CFG["checkpoint_dir"])
    p.add_argument("--max-events",   type=int,   default=None,
                   help="Cap events per sample (useful for quick tests).")
    return p


def main(argv=None):
    args  = build_parser().parse_args(argv)
    cfg   = dict(TRAIN_CFG)   # copy defaults
    cfg.update({
        "epochs"          : args.epochs,
        "batch_size"      : args.batch_size,
        "lr"              : args.lr,
        "hidden_dim"      : args.hidden_dim,
        "num_edge_conv"   : args.num_edge_conv,
        "dropout"         : args.dropout,
        "seed"            : args.seed,
        "checkpoint_dir"  : args.checkpoint_dir,
        "max_events_per_sample": args.max_events,
    })
    train(cfg)


if __name__ == "__main__":
    main()
