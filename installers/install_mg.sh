#!/bin/bash

# Installs MG5_aMC@NLO.
# Expects MGPATH, MGWEB, MGVERSION to be exported by setup.sh.

source utils/utils.sh

function install_mg() {
    color_msg "Installing MG5_aMC@NLO $MGVERSION..." "green"

    mkdir -p "$MGPATH"
    pushd "$MGPATH" &> /dev/null

    # Download and extract
    color_msg "Downloading MG5_aMC@NLO..." "blue"
    wget -O mg5.tar.gz "$MGWEB/$MGVERSION.tar.gz"
    tar -xzf mg5.tar.gz
    rm mg5.tar.gz

    # Configure via a command script
    local mgconfigscript="mgconfigscript"
    rm -f "$mgconfigscript"
    echo "set auto_update 0"             > "$mgconfigscript"
    echo "set automatic_html_opening False" >> "$mgconfigscript"
    echo "set auto_convert_model True"   >> "$mgconfigscript"
    echo "install lhapdf6"               >> "$mgconfigscript"

    # Version folder uses underscores instead of dots
    python "${MGVERSION//./_}/bin/mg5_aMC" -f "$mgconfigscript"

    popd &> /dev/null
    color_msg "MG5_aMC@NLO installed to $MGPATH" "cyan"
}