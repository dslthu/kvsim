#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kvsim/compaction.hpp"
#include "kvsim/hdr_histogram.hpp"
#include "kvsim/pcie_dma.hpp"
#include "kvsim/radix_tree.hpp"
#include "kvsim/roofline.hpp"
#include "kvsim/types.hpp"

namespace kvsim {

struct TraceStep {
  uint64_t step_id = 0;
  uint32_t session_id = 0;
  int64_t parent_step_id = -1;
  uint32_t turn_idx = 0;
  uint32_t branch_id = 0;
  StepPhase phase = StepPhase::Plan;
  double arrival_ms = 0.0;
  double sandbox_wait_ms = 0.0;
  uint32_t page_tokens = 64;
  uint32_t new_turn_tokens = 512;
  uint32_t output_tokens = 192;
  std::vector<BlockHash> block_hashes;
};

struct EngineConfig {
  HardwareSpec hw = HardwareSpec::H100_SXM5();
  ModelSpec model = ModelSpec::Qwen2_5_Coder_32B();
  uint32_t page_size_tokens = 64;
  uint32_t max_batch_seqs = 64;
  uint32_t max_prefill_chunk_tokens = 2048;
  EvictionPolicy eviction_policy = EvictionPolicy::SandboxLease;
  CompactionMode compaction_mode = CompactionMode::None;
  CompactionConfig compaction_cfg{};
  EagleMode eagle_mode = EagleMode::RooflineDynamic;
  uint32_t static_eagle_depth = 5;
  uint32_t static_eagle_nodes = 16;
  double sandbox_short_lease_ms = 2800.0;
  double prefetch_lead_ms = 160.0;
  double eagle_tpot_slo_ms = 48.0;
};

struct SimMetrics {
  uint64_t completed_steps = 0;
  uint64_t batch_iterations = 0;
  uint64_t total_prompt_pages = 0;
  uint64_t hbm_hit_pages = 0;
  uint64_t dram_hit_pages = 0;
  uint64_t prefetched_hit_pages = 0;
  uint64_t miss_pages = 0;
  uint64_t post_sandbox_prompt_pages = 0;
  uint64_t post_sandbox_hbm_hit_pages = 0;
  uint64_t total_prompt_tokens = 0;
  uint64_t effective_prefill_tokens = 0;
  uint64_t total_output_tokens = 0;
  uint64_t pcie_h2d_bytes = 0;
  uint64_t pcie_d2h_bytes = 0;
  double sim_duration_ms = 0.0;
  double output_throughput_tok_s = 0.0;
  double hbm_hit_rate = 0.0;
  double post_sandbox_hbm_hit_rate = 0.0;
  double effective_cache_hit_rate = 0.0;
  double mean_eagle_nodes = 1.0;
  double mean_accepted_tokens = 1.0;
  bool page_conservation_ok = true;
  bool pcie_bw_bound_ok = true;
  HdrHistogram ttft_us{};
  HdrHistogram post_sandbox_ttft_us{};
  HdrHistogram tpot_us{};
};

// O(log N) discrete-event simulation engine combining Continuous Batching, Chunked Prefill,
// Arena RadixTree prefix caching, Full-Duplex PCIe DMA prefetching, Context Compaction,
// and Roofline-Guided Dynamic EAGLE-3 tree depth control.
class SimulationEngine {
 public:
  explicit SimulationEngine(EngineConfig cfg);

  [[nodiscard]] const EngineConfig& Config() const noexcept { return cfg_; }

  [[nodiscard]] SimMetrics Run(const std::vector<TraceStep>& trace);

  [[nodiscard]] static std::vector<TraceStep> LoadTraceJsonl(const std::string& path);

 private:
  EngineConfig cfg_;
};

}  // namespace kvsim
