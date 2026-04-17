#!/bin/bash

# Installs Python3.9.9 and creates a virtual environment under $HERE/.venv.
source utils/utils.sh

# Use all cores minus one for compilation
NCORES=$(nproc)
[[ $NCORES -gt 1 ]] && NCORES=$((NCORES - 1))

function install_python() {
    color_msg "Installing Python $PYTHON_VERSION..." "green"

    mkdir -p "$COMPILATIONDIR"
    pushd "$COMPILATIONDIR" &> /dev/null

    # Download and extract
    curl -sLO "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz"
    tar -xzf "Python-${PYTHON_VERSION}.tgz"
    cd "Python-${PYTHON_VERSION}"

    # Build and install
    source scl_source enable devtoolset-8
    ./configure --prefix="$PYTHON39PATH" \
                --exec-prefix="$PYTHON39PATH" \
                --with-ensurepip \
                --enable-shared \
                --enable-optimizations \
                --with-lto \
                --enable-ipv6
    make -j"$NCORES"
    make install
    popd &> /dev/null

    rm -rf "$COMPILATIONDIR"

    # Create virtual environment
    color_msg "Creating virtual environment at $HERE/.venv..." "green"
    LD_LIBRARY_PATH="$PYTHON39PATH/lib" "$PYTHON39PATH/bin/python3.9" -m venv "$HERE/.venv"
    source "$HERE/.venv/bin/activate"

    # Bootstrap pip and base packages
    pip install --upgrade pip
    pip install numpy
    pip install six
}