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
#include <type_traits>
#include <iostream>
#include "kgraph-timer.h"
#include <CLI/CLI.hpp>
#include "kgraph.h"
#include "kgraph-data.h"

using namespace std;
using namespace kgraph;

typedef KGRAPH_VALUE_TYPE value_type;

int main (int argc, char *argv[]) {
    string data_path;
    string output_path;
    KGraph::IndexParams params;
    unsigned D = 0, skip = 0, gap = 0, synthetic = 0;
    float noise = 0;
    bool raw = false, l2norm = false;

    CLI::App app{"Build a KGraph index"};
    app.set_version_flag("-v,--version", string("KGraph version ") + KGraph::version());
    app.add_option("data,--data", data_path, "Input data path");
    app.add_option("output,--output", output_path, "Output index path");
    app.add_option("-K", params.K, "Number of nearest neighbors")->capture_default_str();
    app.add_option("-C,--controls", params.controls, "Number of control points")->capture_default_str();

    app.option_defaults()->group("Expert options");
    app.add_option("-I,--iterations", params.iterations, "Maximum iterations")->capture_default_str();
    app.add_option("-S", params.S, "Sample size")->capture_default_str();
    app.add_option("-R", params.R, "Reverse neighbor limit")->capture_default_str();
    app.add_option("-L", params.L, "Neighbor pool size")->capture_default_str();
    app.add_option("--delta", params.delta, "Update threshold")->capture_default_str();
    app.add_option("--recall", params.recall, "Target recall")->capture_default_str();
    app.add_option("--prune", params.prune, "Pruning level")->capture_default_str();
    app.add_option("--reverse", params.reverse, "Reverse edge setting")->capture_default_str();
    app.add_option("--noise", noise, "Gaussian noise scale")->capture_default_str();
    app.add_option("--seed", params.seed, "Random seed")->capture_default_str();
    app.add_option("-D,--dim", D, "Vector dimension")->check(CLI::PositiveNumber);
    app.add_option("--skip", skip, "Bytes to skip at the start of the file")->capture_default_str();
    app.add_option("--gap", gap, "Bytes between vectors")->capture_default_str();
    app.add_flag("--raw", raw, "Read raw binary data (requires -D)");
    app.add_option("--synthetic", synthetic, "Generate this many points (requires -D)")->capture_default_str();
    app.add_flag("--l2norm", l2norm, "L2-normalize vectors for cosine similarity");
    CLI11_PARSE(app, argc, argv);

    if ((synthetic && (!D || !data_path.empty())) ||
        (!synthetic && (data_path.empty() || (raw && !D)))) {
        cout << app.help();
        return 0;
    }

    if (params.S == 0) {
        params.S = params.K;
    }

    if (!raw && (synthetic == 0)) {   // read dimension information from the data file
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
    if (synthetic) {
        if (!std::is_floating_point<value_type>::value) {
            throw std::runtime_error("synthetic data not implemented for non-floating-point values.");
        }
        data.resize(synthetic, D);
        cerr << "Generating synthetic data..." << endl;
        default_random_engine rng(params.seed);
        uniform_real_distribution<double> distribution(-1.0, 1.0);
        data.zero(); // important to do that
        for (unsigned i = 0; i < synthetic; ++i) {
            value_type *row = data[i];
            for (unsigned j = 0; j < D; ++j) {
                row[j] = distribution(rng);
            }
        }
    }
    else {
        data.load(data_path, D, skip, gap);
    }
    if (noise != 0) {
        if (!std::is_floating_point<value_type>::value) {
            throw std::runtime_error("noise injection not implemented for non-floating-point value.");
        }
        //tr1::ranlux64_base_01 rng;
        std::default_random_engine rng;
        double sum = 0, sum2 = 0;
        for (unsigned i = 0; i < data.size(); ++i) {
            for (unsigned j = 0; j < data.dim(); ++j) {
                value_type v = data[i][j];
                sum += v;
                sum2 += v * v;
            }
        }
        double total = double(data.size()) * data.dim();
        double avg2 = sum2 / total, avg = sum / total;
        double dev = sqrt(avg2 - avg * avg);
        cerr << "Adding Gaussian noise w/ " << noise << "x sigma(" << dev << ")..." << endl;
        std::normal_distribution<double> gaussian(0, noise * dev);
        for (unsigned i = 0; i < data.size(); ++i) {
            for (unsigned j = 0; j < data.dim(); ++j) {
                data[i][j] += gaussian(rng);
            }
        }
    }
    if (l2norm) {
        cerr << "L2-normalizing data..." << endl;
        data.normalize2();
    }

    MatrixOracle<value_type, metric::l2sqr> oracle(data);
    KGraph::IndexInfo info;
    KGraph *kgraph = KGraph::create(); //(oracle, params, &info);
    {
        WallTimer timer;
        kgraph->build(oracle, params, &info);
        cerr << info.stop_condition << endl;
        cerr << timer.seconds() << "s wall" << endl;
    }
    if (output_path.size()) {
        kgraph->save(output_path.c_str());
    }
    delete kgraph;

    return 0;
}

