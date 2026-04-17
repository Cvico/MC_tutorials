#!/bin/bash

# Basic functions to be used in the installation scripts.

function color_msg() {
    # Prints a message in color.
    # Usage: color_msg "message" "color"
    # Colors: red, green, yellow, blue, magenta, cyan, white
    local message=$1
    local color=$2
    case $color in
        red) echo -e "\033[31m$message\033[0m" ;;
        green) echo -e "\033[32m$message\033[0m" ;;
        yellow) echo -e "\033[33m$message\033[0m" ;;
        blue) echo -e "\033[34m$message\033[0m" ;;
        magenta) echo -e "\033[35m$message\033[0m" ;;
        cyan) echo -e "\033[36m$message\033[0m" ;;
        white) echo -e "\033[37m$message\033[0m" ;;
        *) echo "$message" ;;
    esac
}

function handle_install() {
    # Checks if a program is installed.
    # Skips installation if already installed, unless "fresh_install" is passed as third argument.
    # Usage: handle_install "program_name" "install_function" [fresh_install]
    local program=$1
    local install_function=$2
    local mode=$3
    if command -v $program &> /dev/null; then
        if [[ "$mode" == "fresh_install" ]]; then
            color_msg "Reinstalling $program (fresh_install requested)." "yellow"
            $install_function
        else
            color_msg "$program is already installed. Skipping." "yellow"
            return 0
        fi
    else
        $install_function
    fi  
}

# ---------------------------------------------------------------------------
# MadGraph gridpack production helpers
# ---------------------------------------------------------------------------

function _mg_setup_workdir() {
    # Resolves paths and creates the working directory.
    # Sets globals: PROC_FOLDER, WORKDIR, PROC_CARD, RUN_CARD, CUSTOMIZE_CARDS
    # Usage: _mg_setup_workdir <path/to/proc_folder>
    if [[ -z "$1" ]]; then
        color_msg "Usage: $0 <path/to/proc_folder>" "red"
        return 1
    fi
    PROC_FOLDER=$( basename "$1" )
    WORKDIR="/afs/cern.ch/work/c/cvicovil/private/analyses/mc-tune-exercise/PROCESSES/$PROC_FOLDER"
    PROC_CARD="/afs/cern.ch/work/c/cvicovil/private/analyses/mc-tune-exercise/$1/${PROC_FOLDER%/}_proc_card.dat"
    RUN_CARD="/afs/cern.ch/work/c/cvicovil/private/analyses/mc-tune-exercise/$1/${PROC_FOLDER%/}_run_card.dat"
    CUSTOMIZE_CARDS="/afs/cern.ch/work/c/cvicovil/private/analyses/mc-tune-exercise/$1/${PROC_FOLDER%/}_customizecards.dat"
    mkdir -p "$WORKDIR"
    color_msg "Working directory: $WORKDIR" "cyan"
}

function _mg_run_compilation() {
    # Runs MG5_aMC with the proc_card to compile the process.
    local mg5_bin="/afs/cern.ch/work/c/cvicovil/private/analyses/mc-tune-exercise/generators/MG5_aMC/MG5_aMC_v2_9_27/bin/mg5_aMC"
    color_msg "Running MG5_aMC compilation from $WORKDIR..." "green"
    python3 "$mg5_bin" "$PROC_CARD"
}

function _mg_copy_cards() {
    # Copies run_card and customizecards into the compiled process Cards/ directory.
    local cards_dir="$WORKDIR/$PROC_FOLDER/Cards"
    mkdir -p "$cards_dir"
    if [[ -f "$RUN_CARD" ]]; then
        cp "$RUN_CARD" "$cards_dir/run_card.dat"
        color_msg "Copied run_card.dat" "cyan"
    fi
    if [[ -f "$CUSTOMIZE_CARDS" ]]; then
        cp "$CUSTOMIZE_CARDS" "$cards_dir/customizecards.dat"
        color_msg "Copied customizecards.dat" "cyan"
    fi
}

function _mg_create_makegrid_lo() {
    # Creates the makegrid.dat for LO (MLM) gridpack production.
    local makegrid="$WORKDIR/$PROC_FOLDER/Cards/me5_configuration.txt"
    color_msg "Creating LO makegrid.dat..." "cyan"
    cat > "$WORKDIR/$PROC_FOLDER/Cards/makegrid.dat" <<EOF
# ---- makegrid.dat for LO (MLM merging) ----
shower=OFF
reweight=ON
done
set gridpack True
done
EOF
}

function _mg_create_makegrid_nlo() {
    # Creates the makegrid.dat for NLO (FxFx) gridpack production.
    color_msg "Creating NLO makegrid.dat..." "cyan"
    cat > "$WORKDIR/$PROC_FOLDER/Cards/makegrid.dat" <<EOF
# ---- makegrid.dat for NLO (FxFx merging) ----
shower=OFF
reweight=OFF
done
set gridpack True
done
EOF
}

function _mg_cleanup() {
    # Performs post-generation cleanup operations.
    # TODO: define which files/dirs to remove after gridpack is produced.
    color_msg "Running cleanup in $WORKDIR/$PROC_FOLDER..." "yellow"
    # TODO: add cleanup commands here, e.g.:
    # rm -rf "$WORKDIR/$PROC_FOLDER/Events/"
    # rm -rf "$WORKDIR/$PROC_FOLDER/HTML/"
    color_msg "Cleanup done (placeholder — nothing removed yet)." "yellow"
}

function _mg_package_gridpack_lo() {
    # LO gridpack packaging: MG5_aMC handles this automatically via gridpack mode.
    # The gridpack tarball is produced by MG5 itself when 'set gridpack True' is set.
    color_msg "LO gridpack: MG5_aMC produces the gridpack archive automatically." "green"
    local gridpack_archive="$WORKDIR/${PROC_FOLDER}_gridpack.tar.gz"
    if [[ -f "$WORKDIR/$PROC_FOLDER/${PROC_FOLDER}_gridpack.tar.gz" ]]; then
        mv "$WORKDIR/$PROC_FOLDER/${PROC_FOLDER}_gridpack.tar.gz" "$gridpack_archive"
        color_msg "Gridpack archive moved to: $gridpack_archive" "green"
    else
        color_msg "Warning: expected LO gridpack archive not found. Check MG5 output." "red"
    fi
}

function _mg_package_gridpack_nlo() {
    # NLO gridpack packaging: must be assembled manually.
    color_msg "NLO gridpack: assembling gridpack archive manually..." "green"
    local gridpack_archive="$WORKDIR/${PROC_FOLDER}_gridpack.tar.gz"
    # TODO: adjust the list of files/dirs to include in the NLO gridpack
    pushd "$WORKDIR" &> /dev/null
    tar -czf "$gridpack_archive" \
        "$PROC_FOLDER/Cards/" \
        "$PROC_FOLDER/bin/" \
        "$PROC_FOLDER/lib/" \
        "$PROC_FOLDER/Source/" \
        "$PROC_FOLDER/SubProcesses/" \
        2>/dev/null || color_msg "Warning: some directories were missing during NLO packaging." "yellow"
    popd &> /dev/null
    if [[ -f "$gridpack_archive" ]]; then
        color_msg "NLO gridpack archive created: $gridpack_archive" "green"
    else
        color_msg "Error: NLO gridpack archive was not created." "red"
    fi
}

function mg_gridpack_skeleton() {
    # Main skeleton for gridpack production. Dispatches LO/NLO steps.
    # Usage: mg_gridpack_skeleton <lo|nlo> <path/to/proc_folder>
    local order=$1
    local proc_path=$2

    if [[ -z "$order" || -z "$proc_path" ]]; then
        color_msg "Usage: $0 <path/to/proc_folder>" "red"
        return 1
    fi

    # 1. Set up working directory and resolve paths
    _mg_setup_workdir "$proc_path" || return 1

    # 2. Compile the process with MG5_aMC
    pushd "$WORKDIR" &> /dev/null
    _mg_run_compilation

    # 3. Copy input cards into the compiled process
    _mg_copy_cards

    # 4. Create the makegrid.dat (order-dependent)
    case $order in
        lo)  _mg_create_makegrid_lo  ;;
        nlo) _mg_create_makegrid_nlo ;;
        *)
            color_msg "Unknown order '$order'. Use 'lo' or 'nlo'." "red"
            popd &> /dev/null
            return 1
            ;;
    esac

    # 5. Cleanup (template — fill in _mg_cleanup)
    _mg_cleanup

    # 6. Package the gridpack (order-dependent)
    case $order in
        lo)  _mg_package_gridpack_lo  ;;
        nlo) _mg_package_gridpack_nlo ;;
    esac

    popd &> /dev/null
    color_msg "Gridpack production ($order) complete for $PROC_FOLDER." "green"
}