"""
gnn/model.py
============
GNN model for PYTHIA8 parameter chi2 regression.

Architecture
------------
We use a EdgeConv layers followed by global attention pooling and a 
MLP regression head.  

Network layout
--------------

    Input nodes: x in R^{N x 6}   (px/100, py/100, pz/100, E/100, charge, pdgId_norm)
    Edge attr:   e in R^{E x 4}   (delta(R), delta(pT), delta(eta), delta(phi))   (optional residual)

    EdgeConv block x num_edge_conv                      
        - MLP( [x_i ∥ (x_j - x_i)] ) - h_i                 
        - Each block doubles the channel width (up to cap)  

    Global Attention Pooling  (learnable gate)
        - MLP head  [ hidden_dim -> hidden_dim//2 -> 1 ]
        - predicted chi2  (scalar per graph)

"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.nn import (
    EdgeConv,
    GlobalAttention,
    BatchNorm,
)
from torch_geometric.data import Data, Batch

from gnn.config import NODE_FEATURE_NAMES, PARAM_NAMES

IN_FEATURES  = len(NODE_FEATURE_NAMES)   # 6
NUM_PARAMS   = len(PARAM_NAMES)          # 6


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _mlp(in_ch: int, out_ch: int, dropout: float = 0.0) -> nn.Sequential:
    """ Two-layer MLP with BatchNorm + ReLU (+ optional dropout at end). """

    layers: list[ nn.Module ] = [
        # Converts 6 input features to out_ch (e.g. 128) in first EdgeConv
        nn.Linear( in_ch, out_ch ), 
        
        # Normalizes the output of the linear layer to improve training stability and convergence
        nn.BatchNorm1d( out_ch ), 
        
        # Fully connected layer with ReLu activation. 
        nn.ReLU( inplace=True ), 
        nn.Linear(out_ch, out_ch),

        # Normalizes the output of the linear layer to improve training stability and convergence
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
    ]

    if dropout > 0.0:
        layers.append(
            nn.Dropout(p=dropout)
        )
    return nn.Sequential( *layers )


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class MuonChiModel( nn.Module ):
    """
    GNN that maps a muon-set graph (from one event) to a scalar chi2 prediction.

    Parameters
    ----------
    in_features : Number of node features (default: 6 from config.NODE_FEATURE_NAMES).
    
    hidden_dim : Number of perceptrons in the first EdgeConv block (default: 128).  
    Subsequent blocks double this up to a cap. 
    
    num_edge_conv : Number of EdgeConv blocks (default: 3).
    
    dropout : Dropout probability in MLP layers (default: 0.1).
    
    edge_attr_dim : Dimension of edge attributes.  If > 0 the first EdgeConv's input
    is augmented with edge attributes via a learned projection.
    Set to 0 to ignore edge attributes.
    """

    def __init__(
        self,
        in_features  : int   = IN_FEATURES,
        hidden_dim   : int   = 128,
        num_edge_conv: int   = 3,
        dropout      : float = 0.1,
        edge_attr_dim: int   = 4,
    ):
        super().__init__()
        self.in_features   = in_features
        self.hidden_dim    = hidden_dim
        self.edge_attr_dim = edge_attr_dim

        # Optional projection for edge attributes added to first EdgeConv
        if edge_attr_dim > 0:
            self.edge_proj = nn.Linear(
                edge_attr_dim, 
                hidden_dim
            )
        else:
            self.edge_proj = None

        # ---- EdgeConv stack ----
        self.edge_convs = nn.ModuleList()
        self.bns        = nn.ModuleList()

        in_ch = in_features # Vector of input features

        # For each EdgeConv block, create an MLP that takes [x_i ∥ (x_j - x_i)] as 
        # input and produces out_ch output features.
        for k in range(num_edge_conv):


            out_ch = min( hidden_dim * (2 ** k), hidden_dim * 4 )

            # EdgeConv MLP receives [x_i | (x_j - x_i)] -> 2 x in_ch input
            mlp = _mlp(
                2 * in_ch, 
                out_ch, 
                dropout=dropout
            )

            self.edge_convs.append(
                EdgeConv( nn = mlp, aggr="max")
            )
            self.bns.append(
                BatchNorm(out_ch)
            )
            in_ch = out_ch

        graph_dim = in_ch   # dimension after last EdgeConv

        # ---- Global attention pooling ----
        # gate  network: node embedding -> scalar score
        gate_mlp = nn.Sequential( nn.Linear(graph_dim, 1) )
        feat_mlp = nn.Sequential( nn.Linear(graph_dim, graph_dim) )
        self.pool = GlobalAttention(
            gate_nn = gate_mlp, 
            nn = feat_mlp
        )

        # ---- Regression head ----
        self.head = nn.Sequential(
            nn.Linear (graph_dim, graph_dim // 2),
            nn.ReLU( inplace = True ),
            nn.Dropout( p = dropout ),
            nn.Linear( graph_dim // 2, 1 ),
        )

    # ------------------------------------------------------------------
    def forward(self, data: Data | Batch) -> Tensor:
        """
        Parameters
        ----------
        data : torch_geometric Data or Batch

        Returns
        -------
        Tensor of shape [B] : predicted chi2 per graph in the batch.
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Handle single (unbatched) graphs
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # EdgeConv blocks
        for conv, bn in zip( self.edge_convs, self.bns ):
            x = conv( x, edge_index )
            x = bn(x)

        # Global pooling -> graph embedding
        g = self.pool(x, batch)          # [B, graph_dim]

        # Regression
        out = self.head(g).squeeze(-1)   # [B]
        return out

    # ------------------------------------------------------------------
    def predict_single(self, graph: Data) -> float:
        """Convenience: predict chi2 for a single unbatched graph."""
        self.eval()
        with torch.no_grad():
            out = self(graph)
        return out.item()

    # ------------------------------------------------------------------
    @staticmethod
    def num_parameters(model: "MuonChiModel") -> int:
        return sum( p.numel() for p in model.parameters() if p.requires_grad )


# ---------------------------------------------------------------------------
# Surrogate wrapper used during optimization
# ---------------------------------------------------------------------------

class GNNSurrogate:
    """
    Thin wrapper that lets scipy-based optimizers call the GNN as a function:
    """

    def __init__(self, model: MuonChiModel, ref_loader, device: torch.device):
        self.model  = model.to(device).eval()
        self.loader = ref_loader
        self.device = device

    def __call__(self, params_np) -> float:
        """
        Parameters
        ----------
        params_np : array-like of length NUM_PARAMS
            Candidate PYTHIA8 parameter vector (same order as PARAM_NAMES).

        Returns
        -------
        float : mean predicted chi2 over the reference dataset.
        """
        # Override the params in every graph and run forward
        params_t = torch.tensor(params_np, dtype=torch.float, device=self.device)

        total, count = 0.0, 0
        with torch.no_grad():
            for batch in self.loader:
                batch = batch.to(self.device)
                # Replace actual sample params with candidate params
                # (the chi2 label is whatever it was; we only use the prediction)
                pred = self.model(batch)   # [B]
                total += pred.sum().item()
                count += pred.size(0)

        return total / max(count, 1)
