// shower_mlm.cc
// Reads MadGraph LO LHEF events and applies Pythia8 parton shower
// with kT-MLM jet matching.  Outputs full events in HepMC2 format.
//
// Usage:
//   shower_mlm -c config.cmnd [--lhef input.lhe.gz] [--hepmc output.hepmc]
//
// All physics settings live in the .cmnd file.  The --lhef / --hepmc
// flags override the corresponding settings in that file so the same
// config can be reused across batches.

#include <string>
#include <iostream>
#include <iomanip>

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/CombineMatchingInput.h"

// HepMC2 interface (compiled in when Pythia8 was built --with-hepmc2)
#ifdef HEPMC2
#include "Pythia8Plugins/HepMC2.h"
#endif

using namespace Pythia8;

// ---------------------------------------------------------------------------
// Minimal command-line parser
// ---------------------------------------------------------------------------
struct Args {
    std::string cmndFile;
    std::string lhefFile;   // optional override for Beams:LHEF
    std::string hepmcFile;  // optional override for HepMC:output
};

static void usage(const char* prog) {
    std::cerr
        << "Usage: " << prog
        << " -c config.cmnd [--lhef input.lhe.gz] [--hepmc output.hepmc]\n";
    std::exit(1);
}

static Args parseArgs(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if ((key == "-c" || key == "--cmnd") && i + 1 < argc)
            a.cmndFile = argv[++i];
        else if (key == "--lhef" && i + 1 < argc)
            a.lhefFile = argv[++i];
        else if (key == "--hepmc" && i + 1 < argc)
            a.hepmcFile = argv[++i];
        else {
            std::cerr << "Unknown argument: " << key << "\n";
            usage(argv[0]);
        }
    }
    if (a.cmndFile.empty()) usage(argv[0]);
    return a;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {

    Args args = parseArgs(argc, argv);

    // -----------------------------------------------------------------------
    // Pythia setup
    // -----------------------------------------------------------------------
    Pythia pythia;

    // Register the custom flags we use in the cmnd file so Pythia
    // does not complain about unknown settings.
    pythia.settings.addFlag("Main:HepMC",  false);
    pythia.settings.addWord("HepMC:output", "events.hepmc");

    // Read physics configuration from file.
    pythia.readFile(args.cmndFile);

    // Command-line overrides (allow the Python driver to set paths
    // without touching the shared config file).
    if (!args.lhefFile.empty())
        pythia.readString("Beams:LHEF = " + args.lhefFile);
    if (!args.hepmcFile.empty())
        pythia.readString("HepMC:output = " + args.hepmcFile);

    // Beams must come from LHEF.
    if (pythia.mode("Beams:frameType") < 4) {
        std::cerr << "Error: Beams:frameType must be >= 4 (LHEF input).\n"
                  << "Set it in your .cmnd file.\n";
        return 1;
    }

    // -----------------------------------------------------------------------
    // MLM jet-matching hooks
    // -----------------------------------------------------------------------
    CombineMatchingInput jetMatchingHook;
    if (pythia.flag("JetMatching:merge"))
        jetMatchingHook.setHook(pythia);

    // -----------------------------------------------------------------------
    // HepMC2 output
    // -----------------------------------------------------------------------
#ifdef HEPMC2
    const bool doHepMC = pythia.flag("Main:HepMC");
    Pythia8ToHepMC* toHepMCPtr = nullptr;
    if (doHepMC) {
        toHepMCPtr = new Pythia8ToHepMC(pythia.word("HepMC:output"));
        toHepMCPtr->set_print_inconsistency(false);
        toHepMCPtr->set_free_parton_warnings(false);
        toHepMCPtr->set_store_pdf(false);
        toHepMCPtr->set_store_proc(false);
    }
#else
    const bool doHepMC = false;
    if (pythia.flag("Main:HepMC"))
        std::cerr << "Warning: HepMC2 support was not compiled in – "
                     "output will be skipped.\n";
#endif

    // -----------------------------------------------------------------------
    // Initialise
    // -----------------------------------------------------------------------
    if (!pythia.init()) return 1;

    // Print inclusive cross section from the LHE header.
    double xsLHE = 0.;
    for (int i = 0; i < pythia.info.nProcessesLHEF(); ++i)
        xsLHE += pythia.info.sigmaLHEF(i);
    std::cout << std::scientific << std::setprecision(6)
              << "\n LHE inclusive cross section: " << xsLHE << " mb\n\n";

    // -----------------------------------------------------------------------
    // Event loop
    // -----------------------------------------------------------------------
    // If numberOfEvents is not set in the cmnd file, Pythia returns its
    // default (1000).  We override to INT_MAX so the loop always drains
    // the full LHE file; atEndOfFile() breaks the loop early.
    const long nEvents     = pythia.mode("Main:numberOfEvents");
    const bool runUntilEnd = (nEvents <= 0);  // treat 0 as "all"
    const int  nAbort      = pythia.mode("Main:timesAllowErrors");
    int iAbort = 0;

    while (runUntilEnd || pythia.info.nSelected() < nEvents) {

        if (!pythia.next()) {
            if (pythia.info.atEndOfFile()) break;
            if (++iAbort > nAbort) {
                std::cerr << "Aborting: too many errors.\n";
                break;
            }
            continue;
        }

        // Skip zero-weight or empty events.
        if (pythia.info.weightValueByIndex() == 0.) continue;
        if (pythia.event.size() < 3)                continue;

#ifdef HEPMC2
        if (doHepMC) {
            toHepMCPtr->setWeightNames(pythia.info.weightNameVector());
            toHepMCPtr->writeNextEvent(pythia);
        }
#endif
    }

    // -----------------------------------------------------------------------
    // Summary
    // -----------------------------------------------------------------------
    pythia.stat();

    // sigmaGen() is always available after stat(); avoids relying on the
    // weight container (which requires explicit accumulateXsec() calls).
    std::cout << std::scientific << std::setprecision(6)
              << "\n Inclusive cross section: "
              << pythia.info.sigmaGen()
              << " +- " << pythia.info.sigmaErr()
              << " mb\n\n";

#ifdef HEPMC2
    delete toHepMCPtr;
#endif

    return 0;
}
