#pragma once

#include <cstdint>
#include <vector>

#include "kvsim/types.hpp"

namespace kvsim {

struct PageMeta {
  BlockHash block_hash = 0;
  PageId next_free = kInvalidPage;
  uint32_t ref_count = 0;
  uint32_t pin_count = 0;
  Tier tier = Tier::Evicted;
  bool dma_in_flight = false;
};

// O(1) Slab Paged KV Allocator with dual-tier pools (HBM + Host DRAM),
// intrusive free lists, zero hot-path heap allocation, and Copy-on-Write (CoW) reference counting.
class SlabPageAllocator {
 public:
  SlabPageAllocator(uint32_t hbm_capacity_pages, uint32_t dram_capacity_pages);

  // Hot-path O(1) slab allocation and release.
  [[nodiscard]] PageId Allocate(Tier tier, BlockHash block_hash = 0) noexcept;
  void Retain(PageId id) noexcept;
  bool Release(PageId id) noexcept;

  // Copy-on-Write detach: in-place update if ref_count == 1, else O(1) clone + release.
  [[nodiscard]] PageId CowDetach(PageId id, BlockHash new_hash) noexcept;

  // Pinning prevents eviction during active batch execution or in-flight PCIe DMA.
  void Pin(PageId id) noexcept;
  void Unpin(PageId id) noexcept;
  void SetDmaInFlight(PageId id, bool in_flight) noexcept;

  // Migrates an unpinned page between HBM and Host DRAM slabs while preserving block hash.
  [[nodiscard]] PageId MigrateTier(PageId src_id, Tier dst_tier) noexcept;

  [[nodiscard]] bool IsValid(PageId id) const noexcept { return id < pages_.size(); }
  [[nodiscard]] const PageMeta& GetMeta(PageId id) const noexcept { return pages_[id]; }
  [[nodiscard]] uint32_t Capacity(Tier tier) const noexcept;
  [[nodiscard]] uint32_t Used(Tier tier) const noexcept;
  [[nodiscard]] uint32_t FreeCount(Tier tier) const noexcept;

  // Full O(N) structural audit proving allocated + free == capacity and zero free-list corruption.
  [[nodiscard]] bool VerifyConservation() const noexcept;

 private:
  uint32_t hbm_capacity_ = 0;
  uint32_t dram_capacity_ = 0;
  uint32_t hbm_used_ = 0;
  uint32_t dram_used_ = 0;
  PageId hbm_free_head_ = kInvalidPage;
  PageId dram_free_head_ = kInvalidPage;
  std::vector<PageMeta> pages_;
};

}  // namespace kvsim
