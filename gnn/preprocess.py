"""
gnn/preprocess.py
=================
Convert HepMC2 ASCII output from shower_events into per-sample HDF5 files.

For each event the script extracts all final-state muons (|pdgId| = 13),
storing their four-momenta, pdgId and charge.  Events with fewer than
MIN_MUONS muons are skipped (default: 2, so that Z→μμ is required).

HDF5 layout per file
--------------------
/n_events            scalar int64     - number of stored events
/event_{i}/px        float32 array    - px of each muon  [GeV]
/event_{i}/py        float32 array
/event_{i}/pz        float32 array
/event_{i}/E         float32 array
/event_{i}/pdgId     int32   array    - +/- 13
/event_{i}/charge    float32 array    - +/- 1
/params              JSON string      - PYTHIA8 parameter dict
/chi2                float32 scalar   - chi2/ndof from Rivet (NaN if unknown)
"""

from __future__ import annotations
import argparse
import gzip
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Iterator
import h5py
import numpy as np

logging.basicConfig(
    level=logging.INFO, 
    format="%(levelname)s  %(message)s"
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MUON_PDGID   = 13
MIN_MUONS    = 2      # require at least a Z→μμ pair
FINAL_STATUS = 1      # HepMC2 status code for final-state particles

# ---------------------------------------------------------------------------
# HepMC2 text parser
# ---------------------------------------------------------------------------
def _open_file(path: Path):
    """Return a line iterator for plain or gzipped files."""
    if path.suffix == ".gz":
        return io.TextIOWrapper( gzip.open(path, "rb"), encoding="utf-8" )
    return open(path, "r", encoding="utf-8")


def parse_hepmc2(path: Path) -> Iterator[dict]:
    """
    Yield one dict per event containing lists of final-state muon properties.
    HepMC2 particle line format:
        P <barcode> <pdgId> <px> <py> <pz> <E> <mass> <status> ...
    """
    with _open_file(path) as fh:
        in_event = False
        muons: dict[str, list] = {}

        for raw_line in fh:
            line = raw_line.strip()

            if line.startswith("E "):           # new event header
                if in_event and muons["px"]:    # flush previous event
                    yield muons
                # reset buffers
                muons = {k: [] for k in ("px", "py", "pz", "E", "pdgId", "charge")}
                in_event = True

            elif line.startswith("P ") and in_event:
                parts = line.split()
                # P barcode pdgId px py pz E mass status [...]
                if len(parts) < 9:
                    continue
                try:
                    pdgid  = int(parts[2])
                    status = int(parts[8])
                except (ValueError, IndexError):
                    continue

                if abs(pdgid) == MUON_PDGID and status == FINAL_STATUS:
                    px, py, pz, e = (float(parts[i]) for i in (3, 4, 5, 6))
                    charge = -1.0 if pdgid > 0 else 1.0  # mu- (13) has Q=-1
                    muons["px"].append(px)
                    muons["py"].append(py)
                    muons["pz"].append(pz)
                    muons["E"].append(e)
                    muons["pdgId"].append(pdgid)
                    muons["charge"].append(charge)

        # flush last event
        if in_event and muons and muons["px"]:
            yield muons


# ---------------------------------------------------------------------------
# HDF5 writer
# ---------------------------------------------------------------------------
def write_hdf5(
    hepmc_files : list[Path],
    output_path : Path,
    params      : dict,
    chi2        : float | None,
    min_muons   : int = MIN_MUONS,
) -> None:
    """
    Parse hepmc_files and write a single consolidated HDF5 file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    events: list[dict] = []
    for hf in hepmc_files:
        log.info(f"  Parsing {hf} ...")
        for ev in parse_hepmc2(hf):
            if len(ev["px"]) >= min_muons:
                events.append(
                    {
                        k: np.array(
                            v, 
                            dtype=np.float32 if k != "pdgId" else np.int32
                            )
                            for k, v in ev.items()
                    }
                )

    log.info(f"  Kept {len(events)} events (≥{min_muons} muons)")

    with h5py.File(output_path, "w") as hf:
        hf.create_dataset("n_events", data=np.int64(len(events)))
        hf.attrs["params"] = json.dumps(params)
        hf.attrs["chi2"]   = float(chi2) if chi2 is not None else float("nan")
        hf.attrs["param_names"] = json.dumps(list(params.keys()))

        for i, ev in enumerate(events):
            grp = hf.create_group(f"event_{i}")
            for key, arr in ev.items():
                grp.create_dataset(key, data=arr)

    log.info(f"  Written: {output_path} ({len(events)} events)")


def build_parser() -> argparse.ArgumentParser:
    """ Command-line argument parser for the preprocess script. """
    p = argparse.ArgumentParser(
        description="Convert HepMC2 file(s) to HDF5 for GNN training."
    )

    # This method can be used to either specify hepmcfile or a folder pointing to hepmc files
    src = p.add_mutually_exclusive_group( required=True )

    src.add_argument( "--hepmc", metavar="FILE",
        help="Single HepMC2 file (plain or .gz).",
    )

    src.add_argument( "--hepmc-dir", metavar="DIR",
        help="Directory; all *.hepmc and *.hepmc.gz files will be merged.",
    )

    # Output HDF5 file path
    p.add_argument( "--output", required=True, metavar="FILE",
        help="Output HDF5 file path."
    )
    p.add_argument( "--sample-name", default=None,  metavar="NAME",
        help="Sample name defined in gnn/config.py (overrides --params)."
    )

    # Apply minimal selection of muons
    p.add_argument( "--min-muons",  default=MIN_MUONS, type=int, 
        help=f"Minimum muons per event (default: {MIN_MUONS})."
    )
    return p


def main() -> None:

    """ Main entry point for the preprocess script. """
    args = build_parser().parse_args()

    # ---- resolve PYTHIA8 params ----
    if args.sample_name is not None:
        # look up from config
        repo_root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_root))
        from gnn.config import SAMPLES
        matched = [
            s for s in SAMPLES if s["name"] == args.sample_name
        ]
        
        if not matched:
            sys.exit(f"Sample '{args.sample_name}' not found in gnn/config.py")
        
        params = matched[0]["params"]
        chi2   = matched[0].get("chi2")
    else:
        log.error("No sample name provided; please provide one from gnn/config.py." )

    # ---- resolve HepMC source ----
    if args.hepmc:
        hepmc_files = [Path(args.hepmc)]
    else:
        d = Path(args.hepmc_dir)
        hepmc_files = sorted(
            list(d.glob("*.hepmc")) + list(d.glob("*.hepmc.gz"))
        )
        if not hepmc_files:
            sys.exit(f"No HepMC files found in {d}")

    log.info( f"Processing {len(hepmc_files)} HepMC file(s) to {args.output}" )

    write_hdf5(
        hepmc_files  = hepmc_files,
        output_path  = Path(args.output),
        params       = params,
        chi2         = chi2,
        min_muons    = args.min_muons,
    )


if __name__ == "__main__":
    main()
