#!/bin/bash

# Installs FastJet and its Python extension.

source utils/utils.sh

# Use all cores minus one for compilation
NCORES=$(nproc)
[[ $NCORES -gt 1 ]] && NCORES=$((NCORES - 1))

function install_fastjet() {
    color_msg "Installing FastJet $FASTJET_VERSION..." "green"

    mkdir -p "$COMPILATIONDIR"
    pushd "$COMPILATIONDIR" &> /dev/null

    # Download and extract
    wget "http://fastjet.fr/repo/fastjet-${FASTJET_VERSION}.tar.gz"
    tar -xzf "fastjet-${FASTJET_VERSION}.tar.gz"
    cd "fastjet-${FASTJET_VERSION}"

    # Resolve compilers and Python config
    export CXX=$(command -v g++)
    export PYTHON=$(command -v python3)
    export PYTHON_CONFIG=$(find "$HERE/libraries" -iname "python-config.py" 2>/dev/null | head -1)

    # Build and install
    CXXFLAGS="-std=c++17" ./configure --prefix="$FASTJET_PATH" \
                --enable-pyext=yes
    make -j"$NCORES"
    make check
    make install

    popd &> /dev/null
    rm -rf "$COMPILATIONDIR"

    color_msg "FastJet installed to $FASTJET_PATH" "cyan"
}
