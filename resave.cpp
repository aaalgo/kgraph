/* 
    Copyright (C) 2013,2014 Wei Dong <wdong@wdong.org>. All Rights Reserved.
*/

#include <sys/time.h>
#include <cctype>
#include <random>
#include <iomanip>
#include <type_traits>
#include <CLI/CLI.hpp>
#include "kgraph.h"
#include "kgraph-data.h"

using namespace std;
using namespace kgraph;

class DummyIndexOracle: public IndexOracle {
public:
    /// Returns the size of the dataset.
    virtual unsigned size () const {
        throw 0;
        return 0;
    }
    /// Computes similarity
    /**
     * 0 <= i, j < size() are the index of two objects in the dataset.
     * This method return the distance between objects i and j.
     */
    virtual float operator () (unsigned i, unsigned j) const {
        throw 0;
        return 0;
    }
};

int main (int argc, char *argv[]) {
    string input_path;
    string output_path;
    int format = 0;
    int prune = 0;

    bool no_dist = false;
    CLI::App app{"Resave a KGraph index"};
    app.add_option("input,--input", input_path, "Input index path");
    app.add_option("output,--output", output_path, "Output index path");
    app.add_option("--prune", prune, "Pruning level");
    app.add_flag("--no-dist", no_dist, "Omit distances");
    CLI11_PARSE(app, argc, argv);

    if (input_path.empty()) {
        cout << app.help();
        return 0;
    }

    if (no_dist) format |= kgraph::KGraph::FORMAT_NO_DIST;

    KGraph *kgraph = kgraph::KGraph::create();
    kgraph->load(input_path.c_str());
    if (app.count("--prune")) {
        DummyIndexOracle o;
        kgraph->prune(o, prune);
    }

    if (!output_path.empty()) {
        kgraph->save(output_path.c_str(), format);
    }

    delete kgraph;

    return 0;
}

