// Host unit test: firmware M1 fusion must match the Python estimator (golden_presence.csv).
// Build: g++ -std=c++17 -O2 -I../main host_test.cpp -o host_test && ./host_test golden_presence.csv
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ml/presence.hpp"

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "golden_presence.csv";
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path);
    return 2;
  }
  std::string line;
  int n = 0, bad = 0;
  double max_err = 0.0;
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::vector<double> v;
    std::string cell;
    while (std::getline(ss, cell, ',')) v.push_back(std::stod(cell));
    if (v.size() != 12) continue;
    const float p = hs::presence_update(float(v[0]), v[1] > 0.5, v[2] > 0.5, v[3] > 0.5, v[4] > 0.5, v[5] > 0.5);
    const auto d = hs::n_est(p, float(v[6]));
    double err = std::fabs(p - v[7]);
    for (int k = 0; k < 4; ++k) err = std::fmax(err, std::fabs(d[k] - v[8 + k]));
    max_err = std::fmax(max_err, err);
    if (err > 1e-4) ++bad;
    ++n;
  }
  std::printf("rows=%d mismatches=%d max_abs_err=%.2e\n", n, bad, max_err);
  return (n > 0 && bad == 0) ? 0 : 1;
}
