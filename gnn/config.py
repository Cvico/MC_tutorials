"""
gnn/config.py
=============
Central configuration for the GNN MC-tuning workflow.
PYTHIA8 parameter samples and their chi2 scores (from Rivet) are imported here.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Training samples
# Each entry:
#   "params"  : PYTHIA8 settings dict
#   "chi2"    : chi2 / ndof from Rivet (fill in after analysis runs)
#   "hdf5"    : path to the HDF5 file produced by preprocess.py
#               (can be an absolute path or relative to the repo root)
# ---------------------------------------------------------------------------
import json
with open("gnn/sample_configs.json", "rb") as f:
    SAMPLES = json.load( f )



# ---------------------------------------------------------------------------
# PYTHIA8 parameter names (ordered; defines the regression target vector)
# ---------------------------------------------------------------------------
PARAM_NAMES: list[str] = [
    "SpaceShower:alphaSvalue",
    "TimeShower:alphaSvalue",
    "SigmaProcess:alphaSvalue",
    "MultipartonInteractions:coreRadius",
    "MultipartonInteractions:coreFraction",
    "MultipartonInteractions:ecmPow",
]

# ---------------------------------------------------------------------------
# Parameter ranges (for normalisation and optimization bounds)
# ---------------------------------------------------------------------------
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "SpaceShower:alphaSvalue":              (0.08, 0.16),
    "TimeShower:alphaSvalue":               (0.08, 0.16),
    "SigmaProcess:alphaSvalue":             (0.08, 0.16),
    "MultipartonInteractions:coreRadius":   (0.30, 1.00),
    "MultipartonInteractions:coreFraction": (0.10, 0.95),
    "MultipartonInteractions:ecmPow":       (0.00, 0.08),
}


# ---------------------------------------------------------------------------
# Node features fed to the GNN (in order)
# ---------------------------------------------------------------------------
# For each final-state muon: [px, py, pz, E, charge]
# pdgId ( +/-13 ) is fully determined by charge for muons, but we store it
# separately in HDF5 and include it as a normalised feature.
NODE_FEATURE_NAMES: list[str] = [
    "px", 
    "py", 
    "pz", 
    "E", 
    "charge", 
    "pdgId_norm"
]

#  pdgId_norm = pdgId / 13  ->  +1 for mu+  /  -1 for mu-

# ---------------------------------------------------------------------------
# Training hyper-parameters (override via CLI flags in train.py)
# ---------------------------------------------------------------------------
TRAIN_CFG: dict = {
    "epochs":           200,
    "batch_size":       64,
    "lr":               1e-3,
    "lr_scheduler_patience": 20,
    "weight_decay":     1e-4,
    "val_fraction":     0.15,
    "test_fraction":    0.10,
    "seed":             42,
    "k_neighbours":     None,   # None = fully connected (recommended for ≤4 muons)
    "hidden_dim":       128,
    "num_edge_conv":    3,
    "dropout":          0.1,
    "checkpoint_dir":   "checkpoints/",
}
