#!/bin/bash

# Installs Pythia8.
# Expects PYTHIA8_PATH, PYTHIAWEB, PYTHIAVERSION to be exported by setup.sh.

source utils/utils.sh

# Use all cores minus one for compilation
NCORES=$(nproc)
[[ $NCORES -gt 1 ]] && NCORES=$((NCORES - 1))

function installHEPMC() {

    mkdir -p "$COMPILATIONDIR"
    pushd "$COMPILATIONDIR" &> /dev/null

    wget $HEPMCWEB/hepmc${HEPMCVERSION}.tgz
    tar xvfz hepmc${HEPMCVERSION}.tgz
    mv HepMC-${HEPMCVERSION} src
    cmake3 -DCMAKE_CXX_COMPILER=$(command -v g++) \
        -DCMAKE_BUILD_TYPE=Release \
        -Dbuild_docs:BOOL=OFF \
        -Dmomentum:STRING=MEV \
        -Dlength:STRING=MM \
        -DCMAKE_INSTALL_PREFIX=$HEPMC_PATH \
        -S src \
        -B build
    cmake3 build -L
    cmake3 --build build -- -j$(($(nproc) - 1))
    cmake3 --build build --target install

    popd &> /dev/null
    # rm -rf $COMPILATIONDIR

    color_msg "HEPMC installed to $HEPMC_PATH" "cyan"

}

function install_pythia() {
    color_msg "Installing Pythia8 $PYTHIAVERSION..." "green"

    mkdir -p "$COMPILATIONDIR"
    pushd "$COMPILATIONDIR" &> /dev/null

    # Download and extract
    color_msg "Downloading Pythia8..." "blue"
    wget -O pythia.tar.gz "$PYTHIAWEB/$PYTHIAVERSION.tgz"
    tar -xzf pythia.tar.gz
    rm pythia.tar.gz

    # Build and install
    color_msg "Compiling Pythia8..." "blue"
    cd "$PYTHIAVERSION"
    ./configure --prefix="$PYTHIA8_PATH" \
                --arch=Linux \
                --cxx=g++ \
                --enable-64bit \
                --with-gzip \
                --with-hepmc2="$HEPMC_PATH" \
                --with-fastjet3="$FASTJET_PATH" \
                --cxx-common="-O2 -m64 -pedantic -W -Wall -Wshadow -fPIC -std=c++17" \
                --cxx-shared="-shared -std=c++17"
    # To enable Python bindings, uncomment and adjust:
    # --with-python-bin="$HERE/.venv/bin/" \
    # --with-python-lib="$HERE/.venv/lib/python3.9" \
    # --with-python-include="$HERE/.venv/include/python3.9"
    make -j"$NCORES"
    make install

    popd &> /dev/null
    rm -rf "$COMPILATIONDIR"

    color_msg "Pythia8 installed to $PYTHIA8_PATH" "cyan"
}
