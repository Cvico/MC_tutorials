"""
gnn/dataset.py
==============
Each HDF5 file (produced by preprocess.py) corresponds to one PYTHIA8
parameter sample.  Every event inside it becomes one ``torch_geometric.data.Data``
graph:

    x       - node features [N_muons x F]
              columns: [px, py, pz, E, charge, pdgId_norm]
    edge_index - all pairs (fully connected or k-NN)
    edge_attr  - relative kinematics per edge [delta_R, delta_pT, delta_eta, delta_phi]
    y          - chi2 label (scalar float32, same for all events in the sample)
    params     - PYTHIA8 parameter vector (float32, length = len(PARAM_NAMES))

Node-feature normalisation
--------------------------
Momenta are normalised by ``norm_scale`` (default 100 GeV) so that typical values sit in [-1, 1].

Graph construction
------------------
For Z->mumu events the multiplicity is usually 2-4, so by default every node is
connected to every other node (fully connected, directed, no self-loops).
Set ``k_neighbours=k`` to use k-NN in feature space instead (useful if you
later extend the inputs to include other particle types).
"""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Optional
import h5py
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import to_undirected
from gnn.config import NODE_FEATURE_NAMES, PARAM_NAMES

# ---------------------------------------------------------------------------
# Feature columns and constants
# ---------------------------------------------------------------------------
_F_IDX = {name: i for i, name in enumerate(NODE_FEATURE_NAMES)}
NORM_SCALE = 100.0   # GeV – divides all momentum components


# ---------------------------------------------------------------------------
# Edge construction helpers
# ---------------------------------------------------------------------------
def _fully_connected_edges(n: int) -> torch.Tensor:
    """Return edge_index (2 × E) with all directed pairs, no self-loops."""
    rows, cols = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                rows.append(i)
                cols.append(j)
    return torch.tensor([rows, cols], dtype=torch.long)


def _knn_edges(x: torch.Tensor, k: int) -> torch.Tensor:
    """k-NN graph in node-feature space (Euclidean, directed)."""
    from torch_geometric.nn import knn_graph
    return knn_graph(x, k=min(k, x.size(0) - 1), loop=False)


def _edge_attributes(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """
    Compute 4 relative-kinematics edge features for each directed edge (i→j):
        [delta_R, delta_pT, delta_eta, delta_phi]
    where pT, eta, phi are computed from the raw (px, py, pz, E) columns.

    x is expected in *normalised* units; we undo the scaling to get physics values.
    """
    src, dst = edge_index

    # Recover physical four-vectors
    px  = x[:, 0] * NORM_SCALE
    py  = x[:, 1] * NORM_SCALE
    pz  = x[:, 2] * NORM_SCALE

    pT  = torch.sqrt(px**2 + py**2).clamp(min=1e-6)
    eta = torch.asinh(pz / pT)
    phi = torch.atan2(py, px)

    dpT   = (pT[dst]  - pT[src])  / NORM_SCALE
    deta  = eta[dst]  - eta[src]
    # wrap delta_phi into (-pi, pi)
    dphi  = phi[dst]  - phi[src]
    dphi  = torch.atan2(torch.sin(dphi), torch.cos(dphi))
    dR    = torch.sqrt(deta**2 + dphi**2)

    return torch.stack([dR, dpT, deta, dphi], dim=-1)   # [E, 4]


# ---------------------------------------------------------------------------
# Per-event graph builder
# ---------------------------------------------------------------------------

def event_to_graph(
    group     : h5py.Group,
    chi2      : float,
    params    : list[float],
    k_neighbours: Optional[int] = None,
) -> Data:
    """Convert one HDF5 event group to a ``Data`` object."""
    px     = group["px"][:]
    py     = group["py"][:]
    pz     = group["pz"][:]
    E      = group["E"][:]
    charge = group["charge"][:]
    pdgid  = group["pdgId"][:].astype(np.float32)

    N = len(px)

    # Node features: normalised momenta + charge + pdgId_norm
    x_np = np.stack([
        px  / NORM_SCALE,
        py  / NORM_SCALE,
        pz  / NORM_SCALE,
        E   / NORM_SCALE,
        charge,
        pdgid / 13.0,          # pdgId_norm: +1 for mu+, -1 for mu-
    ], axis=-1).astype(np.float32)

    x = torch.from_numpy(x_np)          # [N, 6]

    # Edges
    if N < 2:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr  = torch.zeros((0, 4), dtype=torch.float)
    elif k_neighbours is not None:
        edge_index = _knn_edges(x, k_neighbours)
        edge_attr  = _edge_attributes(x, edge_index)
    else:
        edge_index = _fully_connected_edges(N)
        edge_attr  = _edge_attributes(x, edge_index)

    y      = torch.tensor([chi2],   dtype=torch.float)
    params_t = torch.tensor(params, dtype=torch.float)   # [P]

    return Data(
        x          = x,
        edge_index = edge_index,
        edge_attr  = edge_attr,
        y          = y,
        params     = params_t,
        num_nodes  = N,
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MuonGraphDataset(Dataset):
    """
    In-memory dataset loaded from one or more HDF5 files.

    Parameters
    ----------
    hdf5_paths : list of path-like
        Paths to the HDF5 files produced by ``preprocess.py``.
    k_neighbours : int or None
        Number of k-NN neighbours for edge construction.
        ``None`` (default) = fully connected.
    max_events_per_sample : int or None
        Cap on events loaded per HDF5 file (None = all).
    """

    def __init__(
        self,
        hdf5_paths          : list[str | Path],
        k_neighbours        : Optional[int] = None,
        max_events_per_sample: Optional[int] = None,
    ):
        super().__init__()
        self._graphs: list[Data] = []
        self._load(hdf5_paths, k_neighbours, max_events_per_sample)

    # ------------------------------------------------------------------
    # Loading
    def _load(self, paths, k_neighbours, max_events):
        for path in paths:
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"HDF5 file not found: {path}")

            with h5py.File(path, "r") as hf:
                chi2_val = float(hf.attrs.get("chi2", float("nan")))
                params_json = hf.attrs.get("params", "{}")
                params_dict = json.loads(params_json)

                # Build ordered parameter vector aligned with PARAM_NAMES
                param_vec: list[float] = []
                for pname in PARAM_NAMES:
                    if pname not in params_dict:
                        raise KeyError(
                            f"Parameter '{pname}' missing in {path}. "
                            "Check gnn/config.py PARAM_NAMES."
                        )
                    param_vec.append(float(params_dict[pname]))

                n_events = int(hf["n_events"][()])
                if max_events is not None:
                    n_events = min(n_events, max_events)

                for i in range(n_events):
                    key = f"event_{i}"
                    if key not in hf:
                        continue
                    graph = event_to_graph(
                        group        = hf[key],
                        chi2         = chi2_val,
                        params       = param_vec,
                        k_neighbours = k_neighbours,
                    )
                    self._graphs.append(graph)

    # ------------------------------------------------------------------
    # PyG Dataset API
    def len(self) -> int:
        return len(self._graphs)

    def get(self, idx: int) -> Data:
        return self._graphs[idx]

    def chi2_stats(self) -> dict:
        """Return min/max/mean chi2 across loaded graphs."""
        vals = np.array([g.y.item() for g in self._graphs])
        return {"min": vals.min(), "max": vals.max(), "mean": vals.mean(),
                "std": vals.std()}
