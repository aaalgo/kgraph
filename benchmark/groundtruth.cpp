// Exact squared L2 for SIFT's integer-valued float32 descriptors.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <vector>

using namespace std;
constexpr unsigned D = 128, K = 100;

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    ifstream in(argv[1], ios::binary);
    in.exceptions(ios::failbit | ios::badbit);
    uint32_t header[3];
    in.read(reinterpret_cast<char *>(header), sizeof header);
    unsigned n = header[1], count = stoul(argv[2]);
    if (header[0] != 4 || header[2] != D || n < 200 || count > n - 200)
        throw runtime_error("Invalid dimensions or sample count");
    vector<array<uint8_t, D>> data(n);
    for (auto &row : data) {
        float x[D];
        in.read(reinterpret_cast<char *>(x), sizeof x);
        for (unsigned j = 0; j < D; ++j) {
            if (!(x[j] >= 0 && x[j] <= 255 && int(x[j]) == x[j]))
                throw runtime_error("Expected byte-valued SIFT data");
            row[j] = x[j];
        }
    }
    // Mirror libstdc++ random_shuffle (pre) and shuffle (post/current).
    vector<unsigned> ids(n), legacy(n);
    iota(ids.begin(), ids.end(), 0);
    legacy = ids;
    srand(1);
    for (unsigned i = 1; i < n; ++i) swap(legacy[i], legacy[rand() % (i + 1)]);
    shuffle(ids.begin(), ids.end(), mt19937(1998));
    ids.erase(ids.begin(), ids.begin() + 100);
    legacy.resize(100);
    sort(legacy.begin(), legacy.end());
    ids.erase(remove_if(ids.begin(), ids.end(), [&](unsigned i) {
        return binary_search(legacy.begin(), legacy.end(), i);
    }), ids.end());
    shuffle(ids.begin(), ids.end(), mt19937(2026));
    vector<array<uint32_t, K + 1>> result(count);
#pragma omp parallel for
    for (unsigned i = 0; i < count; ++i) {
        auto &out = result[i];
        out[0] = ids[i];
        const auto &q = data[ids[i]];
        priority_queue<pair<unsigned, unsigned>> heap;
        for (unsigned j = 0; j < n; ++j) {
            if (j == ids[i]) continue;
            unsigned dist = 0;
#pragma omp simd reduction(+:dist)
            for (unsigned k = 0; k < D; ++k) {
                int diff = int(q[k]) - data[j][k];
                dist += diff * diff;
            }
            // Ascending ID traversal breaks distance ties by smaller ID.
            if (heap.size() == K && dist >= heap.top().first) continue;
            if (heap.size() == K) heap.pop();
            heap.emplace(dist, j);
        }
        for (unsigned k = K; k; --k) {
            out[k] = heap.top().second;
            heap.pop();
        }
    }
    ofstream file(argv[3], ios::binary);
    file.exceptions(ios::failbit | ios::badbit);
    file.write(reinterpret_cast<char *>(result.data()), count * sizeof(result[0]));
    file.close();
}
