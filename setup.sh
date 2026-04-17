#!/bin/bash
# This script is used to steer the exercise steps.
export HERE=`pwd`
export COMPILATIONDIR="$HERE/temp/"
export PATH="$HERE/bin:$PATH"
export PROCESS_COMPILE_DIR="$HERE/PROCESSES/"

# --- Python variables
export PYTHON_VERSION=3.9.9
export PYTHON39PATH="$HERE/libraries/python39"
export PATH=$PYTHON39PATH/bin:$PATH
export PYTHONPATH="$HERE/libraries/python39"
export PATH=$PYTHONPATH/bin:$PATH
export LD_LIBRARY_PATH=$PYTHON39PATH/lib:$LD_LIBRARY_PATH

# --- FastJet variables
export FASTJET_VERSION="${FASTJET_VERSION:-3.4.2}"
export FASTJET_PATH="$HERE/libraries/fastjet"

# ---- HEPMC variables
export HEPMCWEB="http://hepmc.web.cern.ch/hepmc/releases/"
export HEPMCVERSION="2.06.11"
export HEPMC_PATH="$HERE/libraries/hepmc/"
export LD_LIBRARY_PATH=$HEPMC_PATH/lib:$LD_LIBRARY_PATH

# ---- Pythia8 variables
export PYTHIAWEB="https://pythia.org/download/pythia83/"
export PYTHIAVERSION="pythia8317"
export PYTHIA8_PATH="$HERE/libraries/pythia8/"
export LD_LIBRARY_PATH=$PYTHIA8_PATH/lib:$LD_LIBRARY_PATH

# ---- MadGraph variables
export MGWEB="https://launchpad.net/mg5amcnlo/3.0/3.6.x/+download/"
export MGVERSION="MG5_aMC_v2.9.27"
export MGPATH="$HERE/libraries/MG5_aMC/"

# --- Make use of lhapdf from madgraph
export PATH=/$MGPATH/MG5_aMC_v2_9_27/HEPTools/lhapdf6_py3/bin:$PATH
export LD_LIBRARY_PATH=$(lhapdf-config --libdir):$LD_LIBRARY_PATH

program=$1
case $program in
    python)
        if [[ -d "$PYTHON39PATH" ]]; then
            echo "Python $PYTHON_VERSION is already installed at $PYTHON39PATH"
            exit 0
        fi
        source installers/install_python.sh
        install_python
        ;;
    fastjet)
        if [[ -d "$FASTJET_PATH" ]]; then
            echo "FastJet $FASTJET_VERSION is already installed at $FASTJET_PATH"
            exit 0
        fi
        source installers/install_fastjet.sh
        install_fastjet
        ;;
    pythia)
        if [[ -d "$PYTHIA8_PATH" ]]; then
            echo "Pythia8 $PYTHIAVERSION is already installed at $PYTHIA8_PATH"
            exit 0
        fi
        source installers/install_pythia.sh
        installHEPMC
        install_pythia
        ;;
    madgraph)
        if [[ -d "$MGPATH" ]]; then
            echo "MadGraph $MGVERSION is already installed at $MGPATH"
            exit 0
        fi
        source installers/install_mg.sh
        install_mg
        ;;
    *)
        echo "Usage: $0 [install]"
        ;;
esac
