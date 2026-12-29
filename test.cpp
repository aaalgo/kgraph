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
#include <boost/timer/timer.hpp>
#include <CLI/CLI.hpp>
#include <kgraph.h>
#include <kgraph-data.h>

using namespace std;
using namespace kgraph;
typedef KGRAPH_VALUE_TYPE value_type;

int main (int argc, char *argv[]) {
    string input_path;
    string query_path;
    string eval_path;
    unsigned K = default_K, P = default_P;

    CLI::App app{"Build and test a KGraph index"};
    app.add_option("data,--data", input_path, "Input data path");
    app.add_option("query,--query", query_path, "Query path");
    app.add_option("--eval", eval_path, "Ground truth path");
    app.add_option("-K", K, "Number of nearest neighbors")->capture_default_str();
    app.add_option("-P", P, "Search pool size")->capture_default_str();
    CLI11_PARSE(app, argc, argv);

    if (input_path.empty() || query_path.empty()) {
        cout << app.help();
        return 0;
    }

    if (P < K) {
        P = K;
    }

    Matrix<value_type> data;
    Matrix<value_type> query;
    Matrix<unsigned> result;

    data.load_lshkit(input_path);
    query.load_lshkit(query_path);
    unsigned dim = data.dim();
    VectorOracle<Matrix<value_type>, value_type const*> oracle(data,
            [dim](value_type const *a, value_type const *b)
            {
                float r = 0;
                for (unsigned i = 0; i < dim; ++i) {
                    float v = float(a[i]) - (b[i]);
                    r += v * v;
                }
                return r;
            });
    float recall = 0;
    float cost = 0;
    float time = 0;

    result.resize(query.size(), K);
    KGraph::SearchParams params;
    params.K = K;
    params.P = P;
    KGraph *kgraph = KGraph::create();
    {
        KGraph::IndexParams params;
        kgraph->build(oracle, params, NULL);
    }

    boost::timer::auto_cpu_timer timer;
    cerr << "Searching..." << endl;

#pragma omp parallel for reduction(+:cost)
    for (unsigned i = 0; i < query.size(); ++i) {
        KGraph::SearchInfo info;
        kgraph->search(oracle.query(query[i]), params, result[i], &info);
        cost += info.cost;
    }
    cost /= query.size();
    time = timer.elapsed().wall / 1e9;
    delete kgraph;
    if (eval_path.size()) {
        Matrix<unsigned> gs;
        gs.load_lshkit(eval_path);
        BOOST_VERIFY(gs.dim() >= K);
        BOOST_VERIFY(gs.size() >= query.size());
        kgraph::Matrix<float> gs_dist(query.size(), K);
        kgraph::Matrix<float> result_dist(query.size(), K);
#pragma omp parallel for
        for (unsigned i = 0; i < query.size(); ++i) {
            auto const Q = oracle.query(query[i]);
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

