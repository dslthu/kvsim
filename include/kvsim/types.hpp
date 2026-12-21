#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace kvsim {

using PageId = uint32_t;
using SeqId = uint64_t;
using BlockHash = uint64_t;
using TimeNs = int64_t;

inline constexpr PageId kInvalidPage = std::numeric_limits<PageId>::max();
inline constexpr uint32_t kNullNode = std::numeric_limits<uint32_t>::max();

[[nodiscard]] constexpr TimeNs UsToNs(double us) noexcept { return static_cast<TimeNs>(us * 1e3); }
[[nodiscard]] constexpr TimeNs MsToNs(double ms) noexcept { return static_cast<TimeNs>(ms * 1e6); }
[[nodiscard]] constexpr TimeNs SecToNs(double s) noexcept { return static_cast<TimeNs>(s * 1e9); }
[[nodiscard]] constexpr double NsToUs(TimeNs ns) noexcept { return static_cast<double>(ns) * 1e-3; }
[[nodiscard]] constexpr double NsToMs(TimeNs ns) noexcept { return static_cast<double>(ns) * 1e-6; }
[[nodiscard]] constexpr double NsToSec(TimeNs ns) noexcept { return static_cast<double>(ns) * 1e-9; }

[[nodiscard]] constexpr BlockHash Mix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31U);
}

[[nodiscard]] constexpr BlockHash ChainBlockHash(BlockHash parent, uint64_t payload) noexcept {
  return Mix64(parent ^ Mix64(payload));
}

enum class StepPhase : uint8_t { Plan = 0, Edit = 1, Verify = 2 };

[[nodiscard]] constexpr std::string_view StepPhaseName(StepPhase phase) noexcept {
  if (phase == StepPhase::Edit) return "Edit";
  return (phase == StepPhase::Verify) ? "Verify" : "Plan";
}

[[nodiscard]] inline StepPhase ParseStepPhase(std::string_view text) noexcept {
  if (text == "Edit" || text == "edit") return StepPhase::Edit;
  if (text == "Verify" || text == "verify") return StepPhase::Verify;
  return StepPhase::Plan;
}

enum class Tier : uint8_t { HBM = 0, DRAM = 1, Evicted = 2 };
enum class EvictionPolicy : uint8_t { LRU = 0, LRUReactiveSwap = 1, SandboxLease = 2 };
enum class CompactionMode : uint8_t { None = 0, NaiveSummary = 1, PageAlignedAnchor = 2 };
enum class EagleMode : uint8_t { Off = 0, Static = 1, RooflineDynamic = 2 };

// Analytical hardware specification from NVIDIA H100-SXM5-80GB & A100-SXM4-80GB public datasheets.
struct HardwareSpec {
  std::string name = "H100-SXM5-80GB";
  double fp16_tflops = 989.5;        // Dense BF16/FP16 Tensor Core peak TFLOPS (no 2:4 sparsity)
  double hbm_bw_gbps = 3350.0;       // HBM3 peak bandwidth (GB/s)
  double hbm_capacity_gb = 80.0;     // Total HBM capacity (GiB)
  double hbm_kv_pool_gb = 12.0;      // Allocatable HBM KV-cache slab pool (GiB)
  double dram_kv_pool_gb = 96.0;     // Host pinned DRAM KV swap pool (GiB)
  double pcie_h2d_bw_gbps = 56.0;    // PCIe Gen5 x16 unidirectional payload BW (64 GB/s raw)
  double pcie_d2h_bw_gbps = 56.0;    // Full-duplex independent D2H lane BW (GB/s)
  double pcie_setup_us = 1.5;        // Per-DMA transfer descriptor overhead (us)
  double kernel_launch_us = 14.0;    // Per-step ragged schedule + kernel launch latency (us)
  double compute_efficiency = 0.78;  // Calibratable Tensor Core utilization factor eta_comp
  double memory_efficiency = 0.82;   // Calibratable HBM stream utilization factor eta_mem

  [[nodiscard]] static HardwareSpec H100_SXM5() { return HardwareSpec{}; }
  [[nodiscard]] static HardwareSpec A100_SXM4() {
    return {"A100-SXM4-80GB", 312.0, 2039.0, 80.0, 12.0, 96.0, 26.0, 26.0, 2.0, 18.0, 0.76, 0.80};
  }
};

// Public HuggingFace config.json model architecture specification.
struct ModelSpec {
  std::string name = "Qwen2.5-Coder-32B";
  uint32_t num_layers = 64;
  uint32_t hidden_size = 5120;
  uint32_t num_q_heads = 40;
  uint32_t num_kv_heads = 8;
  uint32_t head_dim = 128;
  uint32_t intermediate_size = 27648;
  uint32_t vocab_size = 152064;
  uint32_t bytes_per_weight = 2;
  uint32_t bytes_per_kv_elem = 2;
  uint32_t tp_degree = 1;
  double eagle_alpha = 0.78;

  [[nodiscard]] constexpr uint64_t KvBytesPerTokenPerRank() const noexcept {
    const uint64_t total = 2ULL * num_layers * num_kv_heads * head_dim * bytes_per_kv_elem;
    return total / (tp_degree > 0 ? tp_degree : 1U);
  }
  [[nodiscard]] constexpr uint64_t KvBytesPerPagePerRank(uint32_t page_tokens) const noexcept {
    return KvBytesPerTokenPerRank() * static_cast<uint64_t>(page_tokens);
  }
  [[nodiscard]] constexpr uint64_t LayerLinearParams() const noexcept {
    const uint64_t d = hidden_size, q = static_cast<uint64_t>(num_q_heads) * head_dim;
    const uint64_t kv = static_cast<uint64_t>(num_kv_heads) * head_dim;
    return d * (q + 2ULL * kv) + q * d + 3ULL * d * intermediate_size;
  }
  [[nodiscard]] constexpr uint64_t ActiveParametersTotal() const noexcept {
    return static_cast<uint64_t>(num_layers) * LayerLinearParams() +
           static_cast<uint64_t>(hidden_size) * vocab_size;
  }
  [[nodiscard]] constexpr uint64_t WeightBytesPerRank() const noexcept {
    return (ActiveParametersTotal() * bytes_per_weight) / (tp_degree > 0 ? tp_degree : 1U);
  }
  [[nodiscard]] constexpr uint64_t EagleDraftWeightBytesPerRank() const noexcept {
    const uint64_t params = LayerLinearParams() + 2ULL * hidden_size * hidden_size;
    return (params * bytes_per_weight) / (tp_degree > 0 ? tp_degree : 1U);
  }
  [[nodiscard]] static ModelSpec Qwen2_5_Coder_32B(uint32_t tp = 1) {
    ModelSpec m;
    m.tp_degree = tp > 0 ? tp : 1U;
    return m;
  }
  [[nodiscard]] static ModelSpec Llama_3_1_70B(uint32_t tp = 2) {
    return {"Llama-3.1-70B", 80, 8192, 64, 8, 128, 28672, 128256, 2, 2, tp > 0 ? tp : 2U, 0.76};
  }
};

}  // namespace kvsim
