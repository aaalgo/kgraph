#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <random>
#include <CLI/CLI.hpp>
#include <kgraph.h>
#include <kgraph-data.h>

using namespace std;

int main (int argc, char *argv[]) {
    string data_file;
    string postfix;
    unsigned Q = 1000;

    CLI::App app{"Split a dataset into training and query files"};
    app.add_option("-D,--data", data_file, "Input data path");
    app.add_option("-Q", Q, "Number of queries")->capture_default_str();
    app.add_option("-O", postfix, "Output file prefix");
    CLI11_PARSE(app, argc, argv);

    if (data_file.empty()) {
        cout << app.help();
        return 0;
    }

    kgraph::Matrix<float> data;
    data.load_lshkit(data_file);
    kgraph::Matrix<float> train(data.size() - Q, data.dim());
    kgraph::Matrix<float> test(Q, data.dim());

    vector<unsigned> idx(data.size());
    for (unsigned i = 0; i < idx.size(); ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), std::mt19937{});

    for (unsigned i = 0; i < test.size(); ++i) {
        copy(data[idx[i]], data[idx[i]] + data.dim(), test[i]);
    }
    for (unsigned i = 0; i < train.size(); ++i) {
        copy(data[idx[i + Q]], data[idx[i + Q]] + data.dim(), train[i]);
    }

    train.save_lshkit(postfix + ".data");
    test.save_lshkit(postfix + ".query");

    return 0;
}
