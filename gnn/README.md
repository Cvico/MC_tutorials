# GNN-based PYTHIA8 MC Tuning

Graph Neural Network surrogate for multi-parameter optimisation of PYTHIA8
settings against CMS Z+jets data (CMS-FSQ-16-008).

## Concept

```
HepMC events           HDF5 dataset           GNN training
(per PYTHIA8 config)  → (muon graphs)    →  chi2 regressor
                              ↑
                       Rivet chi2 labels

GP surrogate (param space)  →  Differential evolution  →  optimal params
```

1. **Event generation** – shower LHE files with different PYTHIA8 configurations
   using the existing `bin/shower_events` pipeline.
2. **Rivet analysis** – compute χ²/ndof vs. CMS data for each configuration.
3. **Preprocessing** – convert HepMC output to HDF5, extracting muon kinematics.
4. **Training** – GNN learns to predict χ² from per-event muon graphs.
5. **Optimisation** – GP surrogate in parameter space finds the configuration
   that minimises χ².

## Package layout

```
gnn/
  config.py       ← sample definitions, param bounds, hyper-parameters
  preprocess.py   ← HepMC2 → HDF5 converter
  dataset.py      ← PyTorch Geometric in-memory dataset
  model.py        ← MuonChiModel (ParticleNet-style EdgeConv) + GNNSurrogate
  train.py        ← training loop, checkpointing, per-sample evaluation
  optimize.py     ← GP surrogate + differential_evolution optimisation
  utils.py        ← plotting helpers
  requirements.txt
```

## Quick-start

### 1. Install dependencies

```bash
source .venv/bin/activate
pip install -r gnn/requirements.txt
# PyG sparse backends (adjust torch version):
pip install torch_scatter torch_sparse torch_cluster \
    -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
```

### 2. Convert HepMC events to HDF5

```bash
# Single file, params from config.py, chi2 filled in manually
python -m gnn.preprocess \
    --hepmc       /eos/user/c/cvicovil/comcha/dyLO_MLM/sample_1/batch/events.hepmc \
    --output      data/sample_1.h5 \
    --sample-name sample_1 \
    --chi2        1.34

# Whole directory of batch*.hepmc files
python -m gnn.preprocess \
    --hepmc-dir  /eos/user/c/cvicovil/comcha/dyLO_MLM/sample_1/batch \
    --output     data/sample_1.h5 \
    --sample-name sample_1 \
    --chi2       1.34
```

Repeat for each of the 5 samples.  Then fill in `chi2` values in `gnn/config.py`:

```python
# gnn/config.py
SAMPLES = [
    {
        "name":   "sample_1",
        "params": { ... },
        "chi2":   1.34,        # ← fill in
        "hdf5":   "data/sample_1.h5",
    },
    ...
]
```

### 3. Train the GNN

```bash
python -m gnn.train
# or with overrides:
python -m gnn.train --epochs 300 --hidden-dim 256 --batch-size 128
```

Best checkpoint is saved to `checkpoints/best_model.pt`.

### 4. Optimise PYTHIA8 parameters

```bash
python -m gnn.optimize --checkpoint checkpoints/best_model.pt
```

The script fits a Gaussian Process in the 6-dimensional parameter space and
uses differential evolution to find the minimum.  The result is written to
`results/optimal_params.json` and printed as a PYTHIA8 `.cmnd` snippet.

### 5. Inspect results

```python
from gnn.utils import plot_pred_vs_true, plot_muon_kinematics
import numpy as np

preds  = np.load("results/preds.npy")   # saved by train.py
labels = np.load("results/labels.npy")
plot_pred_vs_true(preds, labels)
```

## Node features

| Feature      | Description                     |
|--------------|---------------------------------|
| `px / 100`   | x-momentum  [GeV / 100]         |
| `py / 100`   | y-momentum                      |
| `pz / 100`   | z-momentum                      |
| `E  / 100`   | energy                          |
| `charge`     | ±1                              |
| `pdgId_norm` | pdgId / 13  (+1 = μ⁻, −1 = μ⁺) |

## Edge features (per directed edge i→j)

| Feature   | Description         |
|-----------|---------------------|
| ΔR        | √(Δη² + Δφ²)       |
| ΔpT       | (pTⱼ − pTᵢ) / 100  |
| Δη        | ηⱼ − ηᵢ             |
| Δφ        | φⱼ − φᵢ (wrapped)  |

## Model architecture

```
Node features [N×6]
        ↓
 EdgeConv block × 3   (128 → 256 → 512 channels, max-aggregation)
        ↓
 Global Attention Pooling  →  graph embedding [512]
        ↓
 MLP head  512 → 256 → 1
        ↓
 predicted χ²  (scalar)
```

All batch-normalised; dropout 0.1 during training.

## Parameter space

| Parameter                                | Range       |
|------------------------------------------|-------------|
| `SpaceShower:alphaSvalue`                | [0.08, 0.16]|
| `TimeShower:alphaSvalue`                 | [0.08, 0.16]|
| `SigmaProcess:alphaSvalue`               | [0.08, 0.16]|
| `MultipartonInteractions:coreRadius`     | [0.30, 1.00]|
| `MultipartonInteractions:coreFraction`   | [0.10, 0.95]|
| `MultipartonInteractions:ecmPow`         | [0.00, 0.08]|

## Notes

- With 5 training samples the GP surrogate has limited extrapolation power.
  Adding more samples (ideally 20–50 covering the parameter space via Latin
  Hypercube Sampling) will significantly improve the optimisation.
- The Monash tune values are:  αS(space)=0.1365, αS(time)=0.1365,
  αS(σ)=0.130, coreRadius=0.4, coreFraction=0.5, ecmPow=0.215.
- Consider using the `bin/shower_mlm` script to do active-learning style
  sampling: generate events at the GP-predicted optimum, run Rivet, add the
  new (params, χ²) point to the dataset, and retrain.
