#include "kvsim/page_allocator.hpp"

#include <vector>

namespace kvsim {

SlabPageAllocator::SlabPageAllocator(uint32_t hbm_capacity_pages, uint32_t dram_capacity_pages)
    : hbm_capacity_(hbm_capacity_pages),
      dram_capacity_(dram_capacity_pages),
      pages_(static_cast<size_t>(hbm_capacity_pages) + static_cast<size_t>(dram_capacity_pages)) {
  if (hbm_capacity_ > 0) {
    hbm_free_head_ = 0;
    for (uint32_t i = 0; i < hbm_capacity_; ++i) {
      pages_[i].next_free = (i + 1U < hbm_capacity_) ? (i + 1U) : kInvalidPage;
    }
  }
  if (dram_capacity_ > 0) {
    const uint32_t end = hbm_capacity_ + dram_capacity_;
    dram_free_head_ = hbm_capacity_;
    for (uint32_t i = hbm_capacity_; i < end; ++i) {
      pages_[i].next_free = (i + 1U < end) ? (i + 1U) : kInvalidPage;
    }
  }
}

PageId SlabPageAllocator::Allocate(Tier tier, BlockHash block_hash) noexcept {
  if (tier != Tier::HBM && tier != Tier::DRAM) return kInvalidPage;
  PageId& head = (tier == Tier::HBM) ? hbm_free_head_ : dram_free_head_;
  uint32_t& used = (tier == Tier::HBM) ? hbm_used_ : dram_used_;
  if (head == kInvalidPage) return kInvalidPage;
  const PageId id = head;
  head = pages_[id].next_free;
  pages_[id] = PageMeta{block_hash, kInvalidPage, 1U, 0U, tier, false};
  ++used;
  return id;
}

void SlabPageAllocator::Retain(PageId id) noexcept {
  if (IsValid(id) && pages_[id].ref_count > 0) ++pages_[id].ref_count;
}

bool SlabPageAllocator::Release(PageId id) noexcept {
  if (!IsValid(id) || pages_[id].ref_count == 0) return false;
  if (pages_[id].ref_count == 1 && (pages_[id].pin_count > 0 || pages_[id].dma_in_flight)) {
    return false;
  }
  if (--pages_[id].ref_count > 0) return false;

  const bool is_hbm = id < hbm_capacity_;
  PageId& head = is_hbm ? hbm_free_head_ : dram_free_head_;
  uint32_t& used = is_hbm ? hbm_used_ : dram_used_;
  pages_[id] = PageMeta{0ULL, head, 0U, 0U, Tier::Evicted, false};
  head = id;
  --used;
  return true;
}

PageId SlabPageAllocator::CowDetach(PageId id, BlockHash new_hash) noexcept {
  if (!IsValid(id) || pages_[id].ref_count == 0) return kInvalidPage;
  if (pages_[id].ref_count == 1) {
    pages_[id].block_hash = new_hash;
    return id;
  }
  const PageId clone = Allocate(pages_[id].tier, new_hash);
  if (clone != kInvalidPage) --pages_[id].ref_count;
  return clone;
}

void SlabPageAllocator::Pin(PageId id) noexcept {
  if (IsValid(id) && pages_[id].ref_count > 0) ++pages_[id].pin_count;
}

void SlabPageAllocator::Unpin(PageId id) noexcept {
  if (IsValid(id) && pages_[id].pin_count > 0) --pages_[id].pin_count;
}

void SlabPageAllocator::SetDmaInFlight(PageId id, bool in_flight) noexcept {
  if (IsValid(id) && pages_[id].ref_count > 0) pages_[id].dma_in_flight = in_flight;
}

PageId SlabPageAllocator::MigrateTier(PageId src_id, Tier dst_tier) noexcept {
  if (!IsValid(src_id) || pages_[src_id].ref_count != 1) return kInvalidPage;
  if (pages_[src_id].pin_count > 0 || pages_[src_id].dma_in_flight) return kInvalidPage;
  if (pages_[src_id].tier == dst_tier) return src_id;
  const PageId dst_id = Allocate(dst_tier, pages_[src_id].block_hash);
  if (dst_id == kInvalidPage) return kInvalidPage;
  if (!Release(src_id)) {
    (void)Release(dst_id);
    return kInvalidPage;
  }
  return dst_id;
}

uint32_t SlabPageAllocator::Capacity(Tier tier) const noexcept {
  return tier == Tier::HBM ? hbm_capacity_ : (tier == Tier::DRAM ? dram_capacity_ : 0U);
}

uint32_t SlabPageAllocator::Used(Tier tier) const noexcept {
  return tier == Tier::HBM ? hbm_used_ : (tier == Tier::DRAM ? dram_used_ : 0U);
}

uint32_t SlabPageAllocator::FreeCount(Tier tier) const noexcept {
  return Capacity(tier) - Used(tier);
}

bool SlabPageAllocator::VerifyConservation() const noexcept {
  const size_t total = static_cast<size_t>(hbm_capacity_) + static_cast<size_t>(dram_capacity_);
  if (pages_.size() != total) return false;

  uint32_t hbm_live = 0, dram_live = 0;
  for (size_t i = 0; i < total; ++i) {
    const Tier expected = (i < hbm_capacity_) ? Tier::HBM : Tier::DRAM;
    if (pages_[i].ref_count > 0) {
      if (pages_[i].tier != expected) return false;
      (expected == Tier::HBM) ? ++hbm_live : ++dram_live;
    } else if (pages_[i].pin_count > 0 || pages_[i].dma_in_flight) {
      return false;
    }
  }
  if (hbm_live != hbm_used_ || dram_live != dram_used_) return false;

  std::vector<uint8_t> seen(total, 0);
  auto walk_list = [&](PageId head, uint32_t lo, uint32_t hi, uint32_t& out_cnt) {
    for (PageId cur = head; cur != kInvalidPage; cur = pages_[cur].next_free) {
      if (cur < lo || cur >= hi || seen[cur] != 0 || pages_[cur].ref_count != 0) return false;
      seen[cur] = 1;
      ++out_cnt;
    }
    return true;
  };
  uint32_t hbm_free = 0, dram_free = 0;
  if (!walk_list(hbm_free_head_, 0, hbm_capacity_, hbm_free)) return false;
  if (!walk_list(dram_free_head_, hbm_capacity_, static_cast<uint32_t>(total), dram_free)) {
    return false;
  }
  return (hbm_live + hbm_free == hbm_capacity_) && (dram_live + dram_free == dram_capacity_);
}

}  // namespace kvsim
