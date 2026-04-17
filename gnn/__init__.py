"""
gnn — Graph Neural Network package for PYTHIA8 MC tuning.

Sub-modules
-----------
config      Central configuration (samples, param names/bounds, hyper-params).
preprocess  HepMC2 → HDF5 converter.
dataset     PyG in-memory dataset (MuonGraphDataset).
model       GNN architecture (MuonChiModel, GNNSurrogate).
train       Training loop and checkpointing.
optimize    GP surrogate optimisation to find optimal PYTHIA8 params.
utils       Plotting and diagnostic utilities.
"""
