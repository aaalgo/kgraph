/* 
    Copyright (C) 2010,2011 Wei Dong <wdong.pku@gmail.com>. All Rights Reserved.

    DISTRIBUTION OF THIS PROGRAM IN EITHER BINARY OR SOURCE CODE FORM MUST BE
    PERMITTED BY THE AUTHOR.
*/
#ifndef KGRAPH_VALUE_TYPE
#define KGRAPH_VALUE_TYPE float
#endif


#include <cctype>
#include <type_traits>
#include <iostream>
#include <boost/timer/progress_display.hpp>
#include <boost/timer/timer.hpp>
#include <CLI/CLI.hpp>
#include <kgraph.h>
#include <kgraph-data.h>

using namespace std;
using namespace kgraph;
typedef KGRAPH_VALUE_TYPE value_type;

int main (int argc, char *argv[]) {
    string input_path;
    string index_path;
    string query_path;
    string output_path;
    string init_path;
    string eval_path;
    unsigned K = default_K, P = default_P;
    unsigned M = default_M, S = default_S, T = default_T;
    bool linear = false, l2norm = false;

    CLI::App app{"Search a KGraph index"};
    app.set_version_flag("-v,--version", string("KGraph version ") + KGraph::version());
    app.add_option("data,--data", input_path, "Input data path");
    app.add_option("index,--index", index_path, "Input index path");
    app.add_option("query,--query", query_path, "Query path");
    app.add_option("output,--output", output_path, "Output path");
    app.add_option("--init", init_path, "Initial neighbors");
    app.add_option("--eval", eval_path, "Ground truth path");
    app.add_option("-K", K, "Number of nearest neighbors")->capture_default_str();
    app.add_option("-P", P, "Search pool size")->capture_default_str();
    app.add_option("-M", M, "Neighbor limit")->capture_default_str();
    app.add_option("-S", S, "Search step size")->capture_default_str();
    app.add_option("-T", T, "Number of trials")->capture_default_str();
    app.add_flag("--linear", linear, "Use exhaustive search");
    app.add_flag("--l2norm", l2norm, "L2-normalize vectors for cosine similarity");
    CLI11_PARSE(app, argc, argv);

    if (input_path.empty() || query_path.empty() || index_path.empty()) {
        cout << app.help();
        return 0;
    }

    if (P < K) {
        P = K;
    }

    Matrix<value_type> data;
    Matrix<value_type> query;
    Matrix<unsigned> result; //(query.size(), U);
    unsigned init = 0;

    data.load_lshkit(input_path);
    query.load_lshkit(query_path);
    if (init_path.size()) {
        result.load_lshkit(init_path);
        BOOST_VERIFY(result.size() == query.size());
        init = result.dim();
        BOOST_VERIFY(init >= K);
    }
    if (l2norm) {
        cerr << "L2-normalizing data..." << endl;
        data.normalize2();
        query.normalize2();
    }
    MatrixOracle<value_type, metric::l2sqr> oracle(data);
    float recall = 0;
    float cost = 0;
    float time = 0;
    if (linear) {
        result.resize(query.size(), K);
        boost::timer::progress_display progress(query.size(), cerr);
        {   // to ensure auto_cpu_timer destruct before "time" computation
            boost::timer::auto_cpu_timer timer;
#pragma omp parallel for
            for (unsigned i = 0; i < query.size(); ++i) {
                oracle.query(query[i]).search(K, default_epsilon, result[i]);
#pragma omp critical
                ++progress;
            }
            time = timer.elapsed().wall / 1e9;
        }
        cost = 1.0;
    }
    else {
        result.resize(query.size(), K);
        KGraph::SearchParams params;
        params.K = K;
        params.M = M;
        params.P = P;
        params.S = S;
        params.T = T;
        params.init = init;
        KGraph *kgraph = KGraph::create();
        kgraph->load(index_path.c_str());
        cerr << "Searching..." << endl;
        boost::timer::progress_display progress(query.size(), cerr);
        {
            boost::timer::auto_cpu_timer timer;
#pragma omp parallel for reduction(+:cost)
            for (unsigned i = 0; i < query.size(); ++i) {
                KGraph::SearchInfo info;
                kgraph->search(oracle.query(query[i]), params, result[i], &info);
#pragma omp critical
                ++progress;
                cost += info.cost;
            }
            time = timer.elapsed().wall / 1e9;
        }
        cost /= query.size();
        //cerr << "Cost: " << cost << endl;
        delete kgraph;
    }
    if (output_path.size()) {
        result.save_lshkit(output_path);
    }
    if (eval_path.size()) {
        Matrix<unsigned> gs;
        gs.load_lshkit(eval_path);
        BOOST_VERIFY(gs.dim() >= K);
        BOOST_VERIFY(gs.size() >= query.size());
        kgraph::Matrix<float> gs_dist(query.size(), K);
        kgraph::Matrix<float> result_dist(query.size(), K);
#pragma omp parallel for
        for (unsigned i = 0; i < query.size(); ++i) {
            auto Q = oracle.query(query[i]);
            float *gs_dist_row = gs_dist[i];
            float *result_dist_row = result_dist[i];
            unsigned const *gs_row = gs[i];
            unsigned const *result_row = result[i];
            for (unsigned k = 0; k < K; ++k) {
                gs_dist_row[k] = Q(gs_row[k]);
                result_dist_row[k] = Q(result_row[k]);
            }
            sort(gs_dist_row, gs_dist_row + K);
            sort(result_dist_row, result_dist_row + K);
        }
        recall = AverageRecall(gs_dist, result_dist, K);
    }
    cout << "Time: " << time << " Recall: " << recall << " Cost: " << cost << endl;

    return 0;
}

