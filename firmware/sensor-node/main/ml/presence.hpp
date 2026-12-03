// M1 baseline presence fusion — C++ twin of homeswarm/core/estimators.py (presence_update,
// n_est_from). Header-only, no ESP-IDF dependency, so it is unit-tested on the host against
// golden vectors produced by the Python code (firmware/sensor-node/test).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace hs {

constexpr float P_FLOOR = 0.02f;
constexpr float DECAY_WITH_MMWAVE = 0.55f;
constexpr float DECAY_PIR_ONLY = 0.90f;
constexpr float HIT_PIR = 0.85f;
constexpr float HIT_MMWAVE = 0.92f;

// One-minute update of p(presence) for a zone.
inline float presence_update(float p, bool pir, bool mmwave, bool has_pir, bool has_mmwave, bool door = false) {
  const bool pir_hit = pir && has_pir;
  const bool mmw_hit = mmwave && has_mmwave;
  if (pir_hit) p = 1.0f - (1.0f - p) * (1.0f - HIT_PIR);
  if (mmw_hit) p = 1.0f - (1.0f - p) * (1.0f - HIT_MMWAVE);
  if (!(pir_hit || mmw_hit)) p *= has_mmwave ? DECAY_WITH_MMWAVE : DECAY_PIR_ONLY;
  if (door) p = std::max(p, 0.5f);
  if (!(has_pir || has_mmwave)) return 0.5f;
  return std::clamp(p, P_FLOOR, 0.999f);
}

// People-count distribution [p0, p1, p2, p3+] from presence and LD2410 energy.
inline std::array<float, 4> n_est(float presence, float mmw_energy) {
  const float n_hat = std::clamp(mmw_energy, 0.0f, 3.0f);
  std::array<float, 4> d{};
  float mx = -1e30f;
  for (int k = 0; k < 4; ++k) mx = std::max(mx, -2.0f * (k - n_hat) * (k - n_hat));
  float sum = 0.0f;
  for (int k = 0; k < 4; ++k) {
    d[k] = std::exp(-2.0f * (k - n_hat) * (k - n_hat) - mx);
    sum += d[k];
  }
  for (auto& v : d) v /= sum;
  d[0] = 0.0f;
  float occ = d[1] + d[2] + d[3];
  occ = std::max(occ, 1e-6f);
  std::array<float, 4> out{};
  for (int k = 1; k < 4; ++k) out[k] = presence * d[k] / occ;
  out[0] = 1.0f - presence;
  return out;
}

}  // namespace hs
