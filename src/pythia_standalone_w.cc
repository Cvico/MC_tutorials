#include <iostream>
#include <string>

#include "Pythia8/Pythia.h"
#include "Pythia8Plugins/HepMC2.h"

using namespace Pythia8;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " config.cmnd\n";
        return 1;
    }

    std::string cmndFile = argv[1];
    Pythia pythia;

    pythia.settings.addFlag("Main:HepMC", false);
    pythia.settings.addWord("HepMC:output", "events.hepmc");
    pythia.readFile(cmndFile);

    if (!pythia.init()) {
        std::cerr << "PYTHIA init failed.\n";
        return 1;
    }

    bool doHepMC = pythia.flag("Main:HepMC");
    Pythia8ToHepMC toHepMC(pythia.word("HepMC:output"));
    toHepMC.set_print_inconsistency(false);
    toHepMC.set_free_parton_warnings(false);

    int nEvents = pythia.mode("Main:numberOfEvents");
    int nAbort  = pythia.mode("Main:timesAllowErrors");
    int iAbort  = 0;

    for (int iEvent = 0; iEvent < nEvents; ++iEvent) {
        if (!pythia.next()) {
            if (++iAbort > nAbort) {
                std::cerr << "Too many errors, aborting.\n";
                break;
            }
            continue;
        }

        if (doHepMC) {
            toHepMC.setWeightNames(pythia.info.weightNameVector());
            toHepMC.writeNextEvent(pythia);
        }
    }

    pythia.stat();
    std::cout << "Wrote HepMC file to: " << pythia.word("HepMC:output") << "\n";
    return 0;
}
