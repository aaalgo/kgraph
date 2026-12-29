/* 
    Copyright (C) 2013,2014 Wei Dong <wdong@wdong.org>. All Rights Reserved.
*/

#ifndef KGRAPH_VALUE_TYPE
#define KGRAPH_VALUE_TYPE float
#endif

#include <sys/time.h>
#include <cctype>
#include <random>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include "kgraph-timer.h"
#include <CLI/CLI.hpp>
#include "kgraph.h"
#include "kgraph-data.h"

using namespace std;
using namespace kgraph;

typedef KGRAPH_VALUE_TYPE value_type;

int main (int argc, char *argv[]) {
    string data_path;
    string input_path;
    string output_path;
    unsigned prune = PRUNE_LEVEL_1 & PRUNE_LEVEL_2;
    unsigned D = 0, skip = 0, gap = 0;
    bool raw = false;

    CLI::App app{"Prune a KGraph index"};
    app.add_option("data,--data", data_path, "Input data path");
    app.add_option("input,--input", input_path, "Input index path");
    app.add_option("output,--output", output_path, "Output index path");
    app.add_option("--prune", prune, "Pruning level")->capture_default_str();
    app.option_defaults()->group("Expert options");
    app.add_option("-D,--dim", D, "Vector dimension")->check(CLI::PositiveNumber);
    app.add_option("--skip", skip, "Bytes to skip at the start of the file")->capture_default_str();
    app.add_option("--gap", gap, "Bytes between vectors")->capture_default_str();
    app.add_flag("--raw", raw, "Read raw binary data (requires -D)");
    CLI11_PARSE(app, argc, argv);

    if (data_path.empty() || input_path.empty() || (raw && !D)) {
        cout << app.help();
        return 0;
    }

    if (!raw) {
        static const unsigned LSHKIT_HEADER = 3;
        ifstream is(data_path.c_str(), ios::binary);
        unsigned header[LSHKIT_HEADER]; /* entry size, row, col */
        is.read((char *)header, sizeof header);
        BOOST_VERIFY(is);
        BOOST_VERIFY(header[0] == sizeof(value_type));
        is.close();
        D = header[2];
        skip = LSHKIT_HEADER * sizeof(unsigned);
        gap = 0;
    }

    Matrix<value_type> data;
    data.load(data_path, D, skip, gap);

    MatrixOracle<value_type, metric::l2sqr> oracle(data);
    KGraph *kgraph = KGraph::create(); //(oracle, params, &info);
    kgraph->load(input_path.c_str());
    {
        WallTimer timer;
        kgraph->prune(oracle, prune);
        cerr << timer.seconds() << "s wall" << endl;
    }
    if (output_path.size()) {
        kgraph->save(output_path.c_str());
    }
    delete kgraph;

    return 0;
}

