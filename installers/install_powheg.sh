#!/bin/bash

# Installs POWHEG-BOX@NLO and the POWHEG-BOX/W as an example
# Expects POWHEGPATH to be exported by setup.sh.

source utils/utils.sh

function install_powheg() {
    color_msg "Installing POWHEG ..." "green"

    mkdir -p "$POWHEGPATH"
    pushd "$POWHEGPATH" &> /dev/null

    # Download and extract
    color_msg "Downloading POWHEG V2..." "blue"

    git clone https://gitlab.com/POWHEG-BOX/V2/POWHEG-BOX-V2.git powhegbox

    pushd powhegbox &> /dev/null
    git submodule update --remote --init W

    pushd W &> /dev/null
    # Now just compile
    make pwhg_main
    color_msg "POWHEG-BOX@NLO installed to $POWHEGPATH" "cyan"

    popd &> /dev/null
    popd &> /dev/null
    popd &> /dev/null
}