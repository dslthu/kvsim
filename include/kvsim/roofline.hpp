#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kvsim/types.hpp"

namespace kvsim {

struct BatchStepDescriptor {
  uint32_t prefill_seqs = 0;
  uint32_t prefill_tokens = 0;
  uint64_t prefill_context_tokens = 0;
  uint32_t decode_seqs = 0;
  uint64_t decode_context_tokens = 0;
  uint64_t unique_kv_tokens = 0;  // Deduplicated physical KV tokens (0 => sum of contexts)
  uint32_t eagle_depth = 0;
  uint32_t eagle_verify_nodes = 1;
};

struct StepCostBreakdown {
  double target_flops = 0.0;
  double target_bytes = 0.0;
  double arithmetic_intensity = 0.0;
  double ridge_intensity = 0.0;
  double compute_time_us = 0.0;
  double memory_time_us = 0.0;
  double draft_time_us = 0.0;
  double total_step_us = 0.0;
  double expected_accepted_tokens = 1.0;
  bool compute_bound = false;
};

struct EagleTreeChoice {
  uint32_t depth = 0;
  uint32_t verify_nodes = 1;
  double expected_accepted_tokens = 1.0;
  double predicted_step_us = 0.0;
  double predicted_goodput_tok_s = 0.0;
};

struct CalibrationSample {
  uint32_t prefill_tokens = 0;
  uint32_t decode_seqs = 0;
  uint64_t total_kv_tokens = 0;
  uint32_t eagle_verify_nodes = 1;
  double measured_step_us = 0.0;
};

struct CalibrationResult {
  double compute_efficiency = 0.78;
  double memory_efficiency = 0.82;
  double kernel_launch_us = 14.0;
  double rmse_us = 0.0;
  double mape_pct = 0.0;
  double r_squared = 0.0;
  size_t sample_count = 0;
};

// Analytical Roofline Model (H100-SXM5 / A100-SXM4 public datasheets):
//   - Exact GQA KV-cache + active parameter byte traffic
//   - Ragged Prefill + EAGLE-3 speculative draft tree verification FLOPs
//   - Roofline ridge-point phase transition & monotonic EAGLE-3 tree depth backoff
//   - Segmented least-squares hardware fitting (`--calibrate-csv`)
class RooflineModel {
 public:
  RooflineModel(HardwareSpec hw, ModelSpec model) noexcept;

  [[nodiscard]] const HardwareSpec& Hardware() const noexcept { return hw_; }
  [[nodiscard]] const ModelSpec& Model() const noexcept { return model_; }

  [[nodiscard]] double RidgeArithmeticIntensity() const noexcept;
  [[nodiscard]] double ExpectedAcceptedTokens(uint32_t depth,
                                              uint32_t verify_nodes) const noexcept;

  [[nodiscard]] StepCostBreakdown EvaluateStep(const BatchStepDescriptor& desc) const noexcept;

  // Selects Pareto-optimal EAGLE-3 tree (depth, verify_nodes) maximizing system goodput
  // subject to TPOT SLO, naturally backing off monotonically past the Roofline ridge point.
  [[nodiscard]] EagleTreeChoice SelectOptimalEagleTree(uint32_t decode_seqs,
                                                       uint64_t decode_context_tokens,
                                                       uint32_t prefill_chunk_tokens = 0,
                                                       uint64_t prefill_context_tokens = 0,
                                                       double max_tpot_slo_ms = 48.0) const noexcept;

  // Fits (compute_efficiency, memory_efficiency, kernel_launch_us) to empirical step timings
  // via iterative partitioned ordinary least squares and updates internal HardwareSpec.
  CalibrationResult Calibrate(const std::vector<CalibrationSample>& samples);

  [[nodiscard]] static std::vector<CalibrationSample> LoadCalibrationCsv(const std::string& path);
  static void WriteSampleCalibrationCsv(const std::string& path, const HardwareSpec& hw,
                                        const ModelSpec& model);

 private:
  HardwareSpec hw_;
  ModelSpec model_;
};

}  // namespace kvsim
