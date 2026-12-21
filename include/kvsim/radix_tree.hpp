#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "kvsim/page_allocator.hpp"
#include "kvsim/types.hpp"

namespace kvsim {

struct EdgeBlock {
  BlockHash hash = 0;
  PageId page_id = kInvalidPage;
  Tier tier = Tier::Evicted;
  uint32_t pin_count = 0;
};

// Exact 64-byte cache-line aligned arena node for compressed prefix radix tree.
struct alignas(64) RadixNode {
  BlockHash first_hash = 0;
  TimeNs last_access_ns = 0;
  TimeNs lease_until_ns = 0;
  uint32_t parent = kNullNode;
  uint32_t first_child = kNullNode;
  uint32_t next_sibling = kNullNode;
  uint32_t edge_offset = 0;
  uint32_t edge_len = 0;
  uint32_t pin_count = 0;
  uint32_t session_id = 0;
  uint32_t hbm_blocks = 0;
  uint32_t dram_blocks = 0;
  uint32_t in_use = 0;
};
static_assert(sizeof(RadixNode) == 64, "RadixNode must fit an exact 64-byte cache line");
static_assert(alignof(RadixNode) == 64, "RadixNode must be 64-byte aligned");

struct PrefixMatchResult {
  uint32_t matched_total = 0;
  uint32_t hbm_hits = 0;
  uint32_t dram_hits = 0;
  uint32_t last_node = 0;
  std::vector<PageId> matched_pages;
};

struct EvictAction {
  BlockHash hash = 0;
  bool demoted_to_dram = false;
  uint64_t demoted_bytes = 0;
};

class RadixTree {
 public:
  RadixTree(SlabPageAllocator& allocator, EvictionPolicy policy,
            TimeNs short_lease_ns = MsToNs(2800.0),
            uint32_t initial_node_arena = 8192,
            uint32_t initial_edge_arena = 131072);

  void SetPolicy(EvictionPolicy policy) noexcept { policy_ = policy; }
  [[nodiscard]] EvictionPolicy Policy() const noexcept { return policy_; }

  // Fast prefix match along compressed arena edges. Updates access timestamps.
  [[nodiscard]] PrefixMatchResult MatchPrefix(std::span<const BlockHash> hashes,
                                              TimeNs now_ns,
                                              bool collect_pages = false) noexcept;

  // Inserts prefix hashes into the radix tree in Tier::HBM, evicting/demoting unpinned victims
  // as needed. Optionally pins inserted blocks for active sequence execution.
  uint32_t InsertPrefix(std::span<const BlockHash> hashes, uint32_t session_id,
                        TimeNs now_ns, bool pin_blocks, uint64_t page_bytes,
                        uint64_t* out_demoted_bytes = nullptr);

  // Promotes any Tier::DRAM blocks along `hashes` into Tier::HBM (used by reactive swap
  // or proactive Sandbox-Lease PCIe prefetch). Returns number of blocks promoted.
  uint32_t PromoteDramPrefix(std::span<const BlockHash> hashes, TimeNs now_ns,
                             uint64_t page_bytes, uint64_t* out_demoted_bytes = nullptr);

  // Pins or unpins matched prefix blocks so active batches & DMA transfers cannot be evicted.
  void PinPrefix(std::span<const BlockHash> hashes) noexcept;
  void UnpinPrefix(std::span<const BlockHash> hashes) noexcept;

  // Attaches a sandbox lease expiry window to a session's cached prefix nodes,
  // and optionally parks long-wait HBM blocks cleanly to DRAM if wait exceeds short_lease_ns_.
  uint32_t SetSessionLease(std::span<const BlockHash> hashes, uint32_t session_id,
                           TimeNs now_ns, TimeNs expected_return_ns, bool proactive_park_dram);

  // Evicts or demotes a single unpinned HBM block according to policy (LRU vs SandboxLease).
  std::optional<EvictAction> EvictOneHbmBlock(TimeNs now_ns, uint64_t page_bytes);

  [[nodiscard]] uint32_t TotalHbmBlocks() const noexcept { return total_hbm_blocks_; }
  [[nodiscard]] uint32_t TotalDramBlocks() const noexcept { return total_dram_blocks_; }
  [[nodiscard]] uint32_t ActiveNodeCount() const noexcept { return active_nodes_; }

 private:
  [[nodiscard]] uint32_t AllocNode() noexcept;
  void FreeNode(uint32_t node_id) noexcept;
  [[nodiscard]] uint32_t FindChild(uint32_t parent_id, BlockHash first_hash) const noexcept;
  [[nodiscard]] uint32_t SplitEdge(uint32_t node_id, uint32_t split_pos);
  bool EnsureHbmSlot(TimeNs now_ns, uint64_t page_bytes, uint64_t* out_demoted_bytes);
  bool EvictOneDramLeafBlock() noexcept;
  [[nodiscard]] double ScoreVictim(const RadixNode& node, uint32_t depth,
                                   TimeNs now_ns) const noexcept;
  [[nodiscard]] bool IsProtectedPath(uint32_t node_id) const noexcept;
  void PruneIfEmptyLeaf(uint32_t node_id) noexcept;

  SlabPageAllocator& allocator_;
  EvictionPolicy policy_;
  TimeNs short_lease_ns_;
  uint32_t root_ = 0;
  uint32_t free_node_head_ = kNullNode;
  uint32_t protected_node_ = kNullNode;
  uint32_t active_nodes_ = 0;
  uint32_t total_hbm_blocks_ = 0;
  uint32_t total_dram_blocks_ = 0;
  std::vector<RadixNode> nodes_;
  std::vector<EdgeBlock> edges_;
};

}  // namespace kvsim
