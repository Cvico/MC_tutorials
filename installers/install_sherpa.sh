#!/bin/bash

# Installs POWHEG-BOX@NLO and the POWHEG-BOX/W as an example
# Expects POWHEGPATH to be exported by setup.sh.

source utils/utils.sh

function install_sherpa() {
    color_msg "Installing SHERPA ..." "green"

    mkdir -p "$COMPILATIONDIR"
    pushd "$COMPILATIONDIR" &> /dev/null

    # Download and extract
    color_msg "Downloading POWHEG V2..." "blue"

    git clone https://gitlab.com/sherpa-team/sherpa.git
    
    pushd sherpa &> /dev/null
    cmake -S . -B $SHERPABUILDPATH -DSHERPA_ENABLE_INSTALL_LIBZIP=ON
    cmake --build $SHERPABUILDPATH -j $(nproc)
    cmake --install $SHERPABUILDPATH
    popd &> /dev/null
    popd &> /dev/null
    color_msg "SHERPA installed to $SHERPABUILDPATH" "cyan"

}