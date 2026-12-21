#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "kvsim/types.hpp"

namespace kvsim {

struct TurnSegment {
  uint32_t turn_idx = 0;
  StepPhase phase = StepPhase::Plan;
  uint32_t tokens = 0;
  uint64_t content_seed = 0;
};

struct CompactionConfig {
  uint32_t page_size_tokens = 64;
  uint32_t system_anchor_tokens = 360;  // Intentionally non-multiple of 64 unless page-aligned!
  uint32_t trigger_tokens = 14336;
  uint32_t target_tokens = 8192;
  uint32_t summary_tokens = 532;        // Variable unaligned mid-history summary length
};

struct CompactionResult {
  std::vector<BlockHash> block_hashes;
  uint32_t total_tokens = 0;
  uint32_t preserved_prefix_pages = 0;
  uint32_t invalidated_pages = 0;
  uint32_t recomputed_tokens = 0;
  uint32_t compaction_count = 0;
};

// Models multi-turn agent context compaction and its interaction with paged prefix block hashing:
//   1. NaiveSummary: Mid-history summary replaces oldest turns right after an unaligned system
//      prompt, shifting downstream token offsets and mutating chained BlockHashes.
//   2. PageAlignedAnchor: Aligns immutable anchor + frozen milestone checkpoints strictly to
//      `page_size_tokens` boundaries, deterministically preserving prefix BlockHashes.
class ContextCompactor {
 public:
  explicit ContextCompactor(CompactionConfig cfg = {}) noexcept : cfg_(cfg) {}

  [[nodiscard]] const CompactionConfig& Config() const noexcept { return cfg_; }

  // Computes resulting paged BlockHashes and exact prefix invalidation count against
  // `previous_turn_hashes` for a multi-turn trajectory up to `turns.back()`.
  [[nodiscard]] CompactionResult BuildTurnContext(
      CompactionMode mode, uint64_t session_seed, std::span<const TurnSegment> turns,
      std::span<const BlockHash> previous_turn_hashes) const;

 private:
  [[nodiscard]] static std::vector<BlockHash> HashTokenStream(
      uint32_t page_tokens, std::span<const uint64_t> token_fingerprints);

  CompactionConfig cfg_;
};

}  // namespace kvsim
