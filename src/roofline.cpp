#include "kvsim/roofline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace kvsim {

namespace {

struct EagleCandidate {
  uint32_t depth;
  uint32_t verify_nodes;
};

constexpr std::array<EagleCandidate, 6> kEagleLadder = {
    {{0U, 1U}, {1U, 2U}, {2U, 4U}, {3U, 7U}, {4U, 12U}, {5U, 20U}}};

bool Solve3x3(std::array<std::array<double, 4>, 3>& aug, std::array<double, 3>& sol) noexcept {
  for (size_t col = 0; col < 3; ++col) {
    size_t pivot = col;
    for (size_t row = col + 1; row < 3; ++row) {
      if (std::abs(aug[row][col]) > std::abs(aug[pivot][col])) pivot = row;
    }
    if (std::abs(aug[pivot][col]) < 1e-12) return false;
    if (pivot != col) std::swap(aug[pivot], aug[col]);
    const double inv = 1.0 / aug[col][col];
    for (size_t j = col; j < 4; ++j) aug[col][j] *= inv;
    for (size_t row = 0; row < 3; ++row) {
      if (row == col) continue;
      const double f = aug[row][col];
      for (size_t j = col; j < 4; ++j) aug[row][j] -= f * aug[col][j];
    }
  }
  sol = {aug[0][3], aug[1][3], aug[2][3]};
  return true;
}

}  // namespace

RooflineModel::RooflineModel(HardwareSpec hw, ModelSpec model) noexcept
    : hw_(std::move(hw)), model_(std::move(model)) {}

double RooflineModel::RidgeArithmeticIntensity() const noexcept {
  const double flops_s = hw_.fp16_tflops * 1e12 * std::clamp(hw_.compute_efficiency, 0.05, 1.0);
  const double bytes_s = hw_.hbm_bw_gbps * 1e9 * std::clamp(hw_.memory_efficiency, 0.05, 1.0);
  return flops_s / std::max(1.0, bytes_s);
}

double RooflineModel::ExpectedAcceptedTokens(uint32_t depth, uint32_t verify_nodes) const noexcept {
  if (depth == 0 || verify_nodes <= 1U) return 1.0;
  const double alpha = std::clamp(model_.eagle_alpha, 0.1, 0.98);
  const double w_eff = std::max(1.0, static_cast<double>(verify_nodes - 1U) / depth);
  const double p_lvl = std::min(0.95, alpha + (1.0 - alpha) * 0.42 * std::log(w_eff));
  double expected = 1.0, survival = 1.0;
  for (uint32_t l = 1; l <= depth; ++l) {
    survival *= p_lvl;
    expected += survival;
  }
  return expected;
}

StepCostBreakdown RooflineModel::EvaluateStep(const BatchStepDescriptor& desc) const noexcept {
  StepCostBreakdown out{};
  out.ridge_intensity = RidgeArithmeticIntensity();
  const uint32_t verify_k = (desc.decode_seqs > 0) ? std::max(1U, desc.eagle_verify_nodes) : 1U;
  const uint64_t q_total =
      static_cast<uint64_t>(desc.prefill_tokens) + static_cast<uint64_t>(desc.decode_seqs) * verify_k;
  if (q_total == 0) return out;

  const double tp = static_cast<double>(std::max(1U, model_.tp_degree));
  const double active_params = static_cast<double>(model_.ActiveParametersTotal()) / tp;
  const double linear_flops = 2.0 * active_params * static_cast<double>(q_total);
  const double attn_coef =
      (4.0 * model_.num_layers * model_.num_q_heads * model_.head_dim) / tp;

  double prefill_attn = 0.0;
  if (desc.prefill_tokens > 0) {
    const double sp = static_cast<double>(std::max(1U, desc.prefill_seqs));
    const double p = static_cast<double>(desc.prefill_tokens);
    prefill_attn = attn_coef * (p * (static_cast<double>(desc.prefill_context_tokens) / sp) +
                                0.5 * p * ((p / sp) + 1.0));
  }
  double decode_attn = 0.0;
  if (desc.decode_seqs > 0) {
    const double b = desc.decode_seqs, k = verify_k, cd = static_cast<double>(desc.decode_context_tokens);
    decode_attn = attn_coef * (k * cd + 0.5 * b * k * (k + 1.0));
  }
  out.target_flops = linear_flops + prefill_attn + decode_attn;

  const uint64_t kv_read = (desc.unique_kv_tokens > 0)
                               ? desc.unique_kv_tokens
                               : (desc.prefill_context_tokens + desc.decode_context_tokens);
  const double weight_bytes = static_cast<double>(model_.WeightBytesPerRank());
  const double kv_bytes =
      static_cast<double>(model_.KvBytesPerTokenPerRank()) * static_cast<double>(kv_read + q_total);
  const double act_bytes =
      (4.0 * model_.num_layers * model_.hidden_size * model_.bytes_per_weight *
       static_cast<double>(q_total)) /
      tp;

  out.target_bytes = weight_bytes + kv_bytes + act_bytes;
  out.arithmetic_intensity = out.target_flops / std::max(1.0, out.target_bytes);

  const double eff_flops_us = hw_.fp16_tflops * 1e6 * std::clamp(hw_.compute_efficiency, 0.05, 1.0);
  const double eff_bytes_us = hw_.hbm_bw_gbps * 1e3 * std::clamp(hw_.memory_efficiency, 0.05, 1.0);
  out.compute_time_us = out.target_flops / eff_flops_us;
  out.memory_time_us = out.target_bytes / eff_bytes_us;
  out.compute_bound = out.compute_time_us > out.memory_time_us;

  if (desc.decode_seqs > 0 && desc.eagle_depth > 0 && verify_k > 1U) {
    const double dw_bytes = static_cast<double>(model_.EagleDraftWeightBytesPerRank());
    const double d_params = dw_bytes / std::max(1U, model_.bytes_per_weight);
    const double d_kv_tok =
        static_cast<double>(model_.KvBytesPerTokenPerRank()) / std::max(1U, model_.num_layers);
    for (uint32_t d = 1; d <= desc.eagle_depth; ++d) {
      const double dq = desc.decode_seqs * (d == 1U ? 1.0 : 2.5);
      const double df = 2.0 * d_params * dq +
                        (attn_coef / model_.num_layers) *
                            (dq * (static_cast<double>(desc.decode_context_tokens) / desc.decode_seqs));
      const double db = dw_bytes + d_kv_tok * (static_cast<double>(kv_read) + dq);
      out.draft_time_us += 6.0 + std::max(df / eff_flops_us, db / eff_bytes_us);
    }
  }

  out.expected_accepted_tokens = ExpectedAcceptedTokens(desc.eagle_depth, verify_k);
  out.total_step_us =
      hw_.kernel_launch_us + std::max(out.compute_time_us, out.memory_time_us) + out.draft_time_us;
  return out;
}

EagleTreeChoice RooflineModel::SelectOptimalEagleTree(uint32_t decode_seqs,
                                                      uint64_t decode_context_tokens,
                                                      uint32_t prefill_chunk_tokens,
                                                      uint64_t prefill_context_tokens,
                                                      double max_tpot_slo_ms) const noexcept {
  if (decode_seqs == 0) return EagleTreeChoice{};
  EagleTreeChoice best{};
  double best_score = -1.0;

  for (const auto& cand : kEagleLadder) {
    const BatchStepDescriptor desc{prefill_chunk_tokens > 0 ? 1U : 0U,
                                   prefill_chunk_tokens,
                                   prefill_context_tokens,
                                   decode_seqs,
                                   decode_context_tokens,
                                   0ULL,
                                   cand.depth,
                                   cand.verify_nodes};
    const StepCostBreakdown cost = EvaluateStep(desc);
    const double tpot_ms = (cost.total_step_us * 1e-3) / cost.expected_accepted_tokens;
    const double goodput =
        (decode_seqs * cost.expected_accepted_tokens) / (cost.total_step_us * 1e-6);

    double score = goodput;
    if (cand.verify_nodes > 1U && cost.compute_time_us > cost.memory_time_us) {
      score /= (1.0 + 0.35 * (cost.compute_time_us / std::max(1.0, cost.memory_time_us) - 1.0));
    }
    if (cand.verify_nodes > 1U && tpot_ms > max_tpot_slo_ms) score *= 0.25;
    if (score > best_score) {
      best_score = score;
      best = {cand.depth, cand.verify_nodes, cost.expected_accepted_tokens, cost.total_step_us,
              goodput};
    }
  }
  return best;
}

CalibrationResult RooflineModel::Calibrate(const std::vector<CalibrationSample>& samples) {
  if (samples.size() < 3U) throw std::invalid_argument("Calibrate requires >= 3 samples");
  HardwareSpec unit_hw = hw_;
  unit_hw.compute_efficiency = 1.0;
  unit_hw.memory_efficiency = 1.0;
  unit_hw.kernel_launch_us = 0.0;
  const RooflineModel unit_model(unit_hw, model_);

  const size_t n = samples.size();
  std::vector<double> f(n), m(n), y(n);
  for (size_t i = 0; i < n; ++i) {
    const BatchStepDescriptor d{samples[i].prefill_tokens > 0 ? 1U : 0U,
                                samples[i].prefill_tokens,
                                0ULL,
                                samples[i].decode_seqs,
                                samples[i].total_kv_tokens,
                                samples[i].total_kv_tokens,
                                0U,
                                std::max(1U, samples[i].eagle_verify_nodes)};
    const StepCostBreakdown c = unit_model.EvaluateStep(d);
    f[i] = c.compute_time_us;
    m[i] = c.memory_time_us;
    y[i] = samples[i].measured_step_us;
  }

  double best_c1 = 1.0 / 0.78, best_c2 = 1.0 / 0.82, best_tau = hw_.kernel_launch_us, best_sse = 1e100;
  for (int ic = 35; ic <= 98; ic += 3) {
    const double c1 = 100.0 / ic;
    for (int im = 35; im <= 98; im += 3) {
      const double c2 = 100.0 / im;
      double sum_diff = 0.0;
      for (size_t i = 0; i < n; ++i) sum_diff += y[i] - std::max(c1 * f[i], c2 * m[i]);
      const double tau = std::max(0.0, sum_diff / static_cast<double>(n));
      double sse = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double err = y[i] - (tau + std::max(c1 * f[i], c2 * m[i]));
        sse += err * err;
      }
      if (sse < best_sse) {
        best_sse = sse;
        best_c1 = c1;
        best_c2 = c2;
        best_tau = tau;
      }
    }
  }

  for (int iter = 0; iter < 30; ++iter) {
    std::array<std::array<double, 4>, 3> aug{};
    size_t comp_cnt = 0, mem_cnt = 0;
    for (size_t i = 0; i < n; ++i) {
      const bool is_comp = (best_c1 * f[i]) >= (best_c2 * m[i]);
      is_comp ? ++comp_cnt : ++mem_cnt;
      const std::array<double, 3> row = {1.0, is_comp ? f[i] : 0.0, is_comp ? 0.0 : m[i]};
      for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) aug[r][c] += row[r] * row[c];
        aug[r][3] += row[r] * y[i];
      }
    }
    if (comp_cnt == 0 || mem_cnt == 0) break;
    std::array<double, 3> sol{};
    if (!Solve3x3(aug, sol)) break;
    best_tau = std::clamp(sol[0], 0.0, 500.0);
    best_c1 = std::clamp(sol[1], 1.0, 10.0);
    best_c2 = std::clamp(sol[2], 1.0, 10.0);
  }

  hw_.compute_efficiency = 1.0 / best_c1;
  hw_.memory_efficiency = 1.0 / best_c2;
  hw_.kernel_launch_us = best_tau;

  double sse = 0.0, ape = 0.0, y_mean = 0.0, sst = 0.0;
  for (double v : y) y_mean += v;
  y_mean /= static_cast<double>(n);
  for (size_t i = 0; i < n; ++i) {
    const double err = y[i] - (best_tau + std::max(best_c1 * f[i], best_c2 * m[i]));
    sse += err * err;
    ape += std::abs(err) / std::max(1e-3, y[i]);
    sst += (y[i] - y_mean) * (y[i] - y_mean);
  }
  return {hw_.compute_efficiency, hw_.memory_efficiency, hw_.kernel_launch_us,
          std::sqrt(sse / static_cast<double>(n)), 100.0 * (ape / static_cast<double>(n)),
          sst > 1e-9 ? (1.0 - sse / sst) : 1.0, n};
}

std::vector<CalibrationSample> RooflineModel::LoadCalibrationCsv(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) throw std::runtime_error("Failed to open calibration CSV: " + path);
  std::vector<CalibrationSample> rows;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line.find("prefill") != std::string::npos) continue;
    for (char& ch : line) {
      if (ch == ',') ch = ' ';
    }
    std::istringstream iss(line);
    CalibrationSample s{};
    if (iss >> s.prefill_tokens >> s.decode_seqs >> s.total_kv_tokens >> s.eagle_verify_nodes >>
        s.measured_step_us) {
      rows.push_back(s);
    }
  }
  return rows;
}

void RooflineModel::WriteSampleCalibrationCsv(const std::string& path, const HardwareSpec& hw,
                                              const ModelSpec& model) {
  std::ofstream out(path);
  if (!out.is_open()) throw std::runtime_error("Failed to write calibration CSV: " + path);
  const RooflineModel ref(hw, model);
  out << "# Synthetic Roofline reference samples (replace with real profiler timings)\n"
      << "prefill_tokens,decode_seqs,total_kv_tokens,eagle_verify_nodes,measured_step_us\n";
  constexpr std::array<std::array<uint32_t, 4>, 10> probes = {{
      {0, 1, 4096, 1},    {0, 4, 16384, 1},   {0, 8, 32768, 4},   {0, 16, 65536, 1},
      {0, 32, 98304, 1},  {512, 0, 2048, 1},  {1024, 4, 16384, 1}, {2048, 0, 8192, 1},
      {4096, 0, 16384, 1}, {8192, 0, 32768, 1},
  }};
  for (const auto& p : probes) {
    const BatchStepDescriptor d{p[0] > 0 ? 1U : 0U, p[0], 0ULL, p[1], p[2], p[2], 0U, p[3]};
    out << p[0] << "," << p[1] << "," << p[2] << "," << p[3] << "," << ref.EvaluateStep(d).total_step_us
        << "\n";
  }
}

}  // namespace kvsim
