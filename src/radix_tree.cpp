#include "kvsim/radix_tree.hpp"

#include <algorithm>
#include <limits>

namespace kvsim {

RadixTree::RadixTree(SlabPageAllocator& allocator, EvictionPolicy policy, TimeNs short_lease_ns,
                     uint32_t initial_node_arena, uint32_t initial_edge_arena)
    : allocator_(allocator), policy_(policy), short_lease_ns_(short_lease_ns) {
  nodes_.reserve(std::max(64U, initial_node_arena));
  edges_.reserve(std::max(256U, initial_edge_arena));
  RadixNode root{};
  root.in_use = 1;
  nodes_.push_back(root);
  active_nodes_ = 1;
}

uint32_t RadixTree::AllocNode() noexcept {
  if (free_node_head_ != kNullNode) {
    const uint32_t id = free_node_head_;
    free_node_head_ = nodes_[id].next_sibling;
    nodes_[id] = RadixNode{};
    nodes_[id].in_use = 1;
    ++active_nodes_;
    return id;
  }
  const uint32_t id = static_cast<uint32_t>(nodes_.size());
  RadixNode fresh{};
  fresh.in_use = 1;
  nodes_.push_back(fresh);
  ++active_nodes_;
  return id;
}

void RadixTree::FreeNode(uint32_t node_id) noexcept {
  if (node_id == 0 || node_id >= nodes_.size() || nodes_[node_id].in_use == 0) return;
  nodes_[node_id] = RadixNode{};
  nodes_[node_id].next_sibling = free_node_head_;
  free_node_head_ = node_id;
  --active_nodes_;
}

uint32_t RadixTree::FindChild(uint32_t parent_id, BlockHash first_hash) const noexcept {
  for (uint32_t c = nodes_[parent_id].first_child; c != kNullNode; c = nodes_[c].next_sibling) {
    if (nodes_[c].edge_len > 0 && nodes_[c].first_hash == first_hash) return c;
  }
  return kNullNode;
}

bool RadixTree::IsProtectedPath(uint32_t node_id) const noexcept {
  for (uint32_t cur = protected_node_; cur != kNullNode && cur != root_; cur = nodes_[cur].parent) {
    if (cur == node_id) return true;
  }
  return false;
}

uint32_t RadixTree::SplitEdge(uint32_t node_id, uint32_t split_pos) {
  const uint32_t mid_id = AllocNode(), p = nodes_[node_id].parent;
  const uint32_t orig_off = nodes_[node_id].edge_offset, orig_len = nodes_[node_id].edge_len;
  if (nodes_[p].first_child == node_id) {
    nodes_[p].first_child = mid_id;
  } else {
    for (uint32_t c = nodes_[p].first_child; c != kNullNode; c = nodes_[c].next_sibling) {
      if (nodes_[c].next_sibling == node_id) {
        nodes_[c].next_sibling = mid_id;
        break;
      }
    }
  }
  nodes_[mid_id] = RadixNode{edges_[orig_off].hash, nodes_[node_id].last_access_ns,
                             nodes_[node_id].lease_until_ns, p, node_id,
                             nodes_[node_id].next_sibling, orig_off, split_pos, 0U,
                             nodes_[node_id].session_id, 0U, 0U, 1U};
  nodes_[node_id].parent = mid_id;
  nodes_[node_id].next_sibling = kNullNode;
  nodes_[node_id].edge_offset = orig_off + split_pos;
  nodes_[node_id].edge_len = orig_len - split_pos;
  nodes_[node_id].first_hash = edges_[orig_off + split_pos].hash;

  auto recount = [&](uint32_t id, uint32_t off, uint32_t len) {
    uint32_t hbm = 0, dram = 0, pin = 0;
    for (uint32_t i = 0; i < len; ++i) {
      if (edges_[off + i].tier == Tier::HBM) ++hbm;
      if (edges_[off + i].tier == Tier::DRAM) ++dram;
      pin += edges_[off + i].pin_count;
    }
    nodes_[id].hbm_blocks = hbm;
    nodes_[id].dram_blocks = dram;
    nodes_[id].pin_count = pin;
  };
  recount(mid_id, orig_off, split_pos);
  recount(node_id, orig_off + split_pos, orig_len - split_pos);
  return mid_id;
}

void RadixTree::PruneIfEmptyLeaf(uint32_t node_id) noexcept {
  while (node_id != root_ && node_id != kNullNode) {
    if (IsProtectedPath(node_id) || nodes_[node_id].edge_len > 0 ||
        nodes_[node_id].first_child != kNullNode) {
      break;
    }
    const uint32_t p = nodes_[node_id].parent;
    if (nodes_[p].first_child == node_id) {
      nodes_[p].first_child = nodes_[node_id].next_sibling;
    } else {
      for (uint32_t c = nodes_[p].first_child; c != kNullNode; c = nodes_[c].next_sibling) {
        if (nodes_[c].next_sibling == node_id) {
          nodes_[c].next_sibling = nodes_[node_id].next_sibling;
          break;
        }
      }
    }
    FreeNode(node_id);
    node_id = p;
  }
}

bool RadixTree::EvictOneDramLeafBlock() noexcept {
  uint32_t best_leaf = kNullNode;
  TimeNs oldest = std::numeric_limits<TimeNs>::max();
  for (uint32_t id = 1; id < nodes_.size(); ++id) {
    const RadixNode& n = nodes_[id];
    if (n.in_use == 0 || n.first_child != kNullNode || n.edge_len == 0 || IsProtectedPath(id)) continue;
    const EdgeBlock& tail = edges_[n.edge_offset + n.edge_len - 1U];
    if (tail.tier == Tier::DRAM && tail.pin_count == 0 && n.last_access_ns < oldest) {
      oldest = n.last_access_ns;
      best_leaf = id;
    }
  }
  if (best_leaf == kNullNode) return false;
  const uint32_t tail_idx = nodes_[best_leaf].edge_offset + nodes_[best_leaf].edge_len - 1U;
  if (!allocator_.Release(edges_[tail_idx].page_id)) return false;
  edges_[tail_idx] = EdgeBlock{};
  --nodes_[best_leaf].edge_len;
  --nodes_[best_leaf].dram_blocks;
  --total_dram_blocks_;
  if (nodes_[best_leaf].edge_len > 0) nodes_[best_leaf].first_hash = edges_[nodes_[best_leaf].edge_offset].hash;
  else PruneIfEmptyLeaf(best_leaf);
  return true;
}

double RadixTree::ScoreVictim(const RadixNode& node, uint32_t depth, TimeNs now_ns) const noexcept {
  const double db = static_cast<double>(depth) * 1e3;
  if (policy_ != EvictionPolicy::SandboxLease || node.lease_until_ns <= now_ns) {
    return static_cast<double>(node.last_access_ns) - db;
  }
  const TimeNs rem = node.lease_until_ns - now_ns;
  return (rem > short_lease_ns_) ? (1e16 - static_cast<double>(rem) - db)
                                 : (2e16 + static_cast<double>(short_lease_ns_ - rem) - db);
}

std::optional<EvictAction> RadixTree::EvictOneHbmBlock(TimeNs now_ns, uint64_t page_bytes) {
  const bool allow_dram = (policy_ != EvictionPolicy::LRU) && (allocator_.Capacity(Tier::DRAM) > 0);
  uint32_t best_node = kNullNode, best_slot = 0;
  double best_score = std::numeric_limits<double>::infinity();
  auto depth_of = [&](uint32_t id, uint32_t local_len) {
    uint32_t d = local_len;
    for (uint32_t p = nodes_[id].parent; p != root_ && p != kNullNode; p = nodes_[p].parent) d += nodes_[p].edge_len;
    return d;
  };

  for (uint32_t id = 1; id < nodes_.size(); ++id) {
    const RadixNode& n = nodes_[id];
    if (n.in_use == 0 || n.hbm_blocks == 0 || n.edge_len == 0 || IsProtectedPath(id)) continue;
    if (!allow_dram) {
      if (n.first_child != kNullNode) continue;
      const uint32_t tail = n.edge_offset + n.edge_len - 1U;
      if (edges_[tail].tier != Tier::HBM || edges_[tail].pin_count > 0) continue;
      const double s = ScoreVictim(n, depth_of(id, n.edge_len), now_ns);
      if (s < best_score) {
        best_score = s;
        best_node = id;
        best_slot = tail;
      }
    } else {
      bool child_hbm = false;
      for (uint32_t c = n.first_child; c != kNullNode; c = nodes_[c].next_sibling) {
        if (nodes_[c].hbm_blocks > nodes_[c].pin_count) child_hbm = true;
      }
      int64_t cand = -1;
      for (int64_t i = static_cast<int64_t>(n.edge_len) - 1; i >= 0; --i) {
        const uint32_t idx = n.edge_offset + static_cast<uint32_t>(i);
        if (edges_[idx].tier == Tier::HBM && edges_[idx].pin_count == 0) {
          cand = idx;
          break;
        }
      }
      if (cand < 0) continue;
      const double s = ScoreVictim(n, depth_of(id, static_cast<uint32_t>(cand) - n.edge_offset + 1U), now_ns) +
                       (child_hbm ? 5e14 : 0.0);
      if (s < best_score) {
        best_score = s;
        best_node = id;
        best_slot = static_cast<uint32_t>(cand);
      }
    }
  }
  if (best_node == kNullNode) return std::nullopt;
  EdgeBlock& blk = edges_[best_slot];
  const BlockHash h = blk.hash;

  if (allow_dram) {
    if (allocator_.FreeCount(Tier::DRAM) == 0) (void)EvictOneDramLeafBlock();
    if (allocator_.FreeCount(Tier::DRAM) > 0) {
      const PageId dram_id = allocator_.MigrateTier(blk.page_id, Tier::DRAM);
      if (dram_id != kInvalidPage) {
        blk.page_id = dram_id;
        blk.tier = Tier::DRAM;
        --nodes_[best_node].hbm_blocks;
        ++nodes_[best_node].dram_blocks;
        --total_hbm_blocks_;
        ++total_dram_blocks_;
        return EvictAction{h, true, page_bytes};
      }
    }
    if (nodes_[best_node].first_child != kNullNode ||
        best_slot != nodes_[best_node].edge_offset + nodes_[best_node].edge_len - 1U) {
      return std::nullopt;
    }
  }
  if (!allocator_.Release(blk.page_id)) return std::nullopt;
  blk = EdgeBlock{};
  --nodes_[best_node].edge_len;
  --nodes_[best_node].hbm_blocks;
  --total_hbm_blocks_;
  if (nodes_[best_node].edge_len > 0) nodes_[best_node].first_hash = edges_[nodes_[best_node].edge_offset].hash;
  else PruneIfEmptyLeaf(best_node);
  return EvictAction{h, false, 0ULL};
}

bool RadixTree::EnsureHbmSlot(TimeNs now_ns, uint64_t page_bytes, uint64_t* out_demoted_bytes) {
  if (allocator_.FreeCount(Tier::HBM) > 0) return true;
  auto act = EvictOneHbmBlock(now_ns, page_bytes);
  if (!act.has_value()) return false;
  if (out_demoted_bytes != nullptr) *out_demoted_bytes += act->demoted_bytes;
  return allocator_.FreeCount(Tier::HBM) > 0;
}

uint32_t RadixTree::InsertPrefix(std::span<const BlockHash> hashes, uint32_t session_id,
                                 TimeNs now_ns, bool pin_blocks, uint64_t page_bytes,
                                 uint64_t* out_demoted_bytes) {
  uint32_t curr = root_, ready = 0;
  for (size_t pos = 0; pos < hashes.size();) {
    protected_node_ = curr;
    const uint32_t child = FindChild(curr, hashes[pos]);
    if (child == kNullNode) {
      const uint32_t new_off = static_cast<uint32_t>(edges_.size());
      uint32_t added = 0;
      for (; pos < hashes.size(); ++pos) {
        if (!EnsureHbmSlot(now_ns, page_bytes, out_demoted_bytes)) break;
        const PageId pid = allocator_.Allocate(Tier::HBM, hashes[pos]);
        if (pid == kInvalidPage) break;
        if (pin_blocks) allocator_.Pin(pid);
        edges_.push_back(EdgeBlock{hashes[pos], pid, Tier::HBM, pin_blocks ? 1U : 0U});
        ++added;
        ++total_hbm_blocks_;
        ++ready;
      }
      if (added > 0) {
        const uint32_t leaf = AllocNode();
        nodes_[leaf] = RadixNode{edges_[new_off].hash, now_ns, 0, curr, kNullNode,
                                 nodes_[curr].first_child, new_off, added,
                                 pin_blocks ? added : 0U, session_id, added, 0U, 1U};
        nodes_[curr].first_child = leaf;
      }
      break;
    }
    nodes_[child].last_access_ns = now_ns;
    nodes_[child].session_id = session_id;
    protected_node_ = child;
    const uint32_t len = nodes_[child].edge_len;
    uint32_t i = 0;
    for (; i < len && pos < hashes.size(); ++i, ++pos) {
      const uint32_t slot = nodes_[child].edge_offset + i;
      if (edges_[slot].hash != hashes[pos]) {
        curr = SplitEdge(child, i);
        goto next_level;
      }
      if (edges_[slot].tier == Tier::DRAM && EnsureHbmSlot(now_ns, page_bytes, out_demoted_bytes)) {
        const PageId hbm_pid = allocator_.MigrateTier(edges_[slot].page_id, Tier::HBM);
        if (hbm_pid != kInvalidPage) {
          edges_[slot].page_id = hbm_pid;
          edges_[slot].tier = Tier::HBM;
          ++nodes_[child].hbm_blocks;
          --nodes_[child].dram_blocks;
          ++total_hbm_blocks_;
          --total_dram_blocks_;
        }
      }
      if (pin_blocks && edges_[slot].page_id != kInvalidPage) {
        allocator_.Pin(edges_[slot].page_id);
        ++edges_[slot].pin_count;
        ++nodes_[child].pin_count;
      }
      ++ready;
    }
    if (i < len) break;
    curr = child;
  next_level:;
  }
  protected_node_ = kNullNode;
  return ready;
}

namespace {
template <typename NodeFn, typename SlotFn>
void WalkTreePrefix(uint32_t root, std::vector<RadixNode>& nodes, std::vector<EdgeBlock>& edges,
                    std::span<const BlockHash> hashes, NodeFn&& on_node, SlotFn&& on_slot) {
  uint32_t curr = root;
  size_t pos = 0;
  while (pos < hashes.size()) {
    uint32_t child = kNullNode;
    for (uint32_t c = nodes[curr].first_child; c != kNullNode; c = nodes[c].next_sibling) {
      if (nodes[c].edge_len > 0 && nodes[c].first_hash == hashes[pos]) {
        child = c;
        break;
      }
    }
    if (child == kNullNode) break;
    on_node(child);
    const uint32_t len = nodes[child].edge_len;
    uint32_t i = 0;
    for (; i < len && pos < hashes.size(); ++i, ++pos) {
      const uint32_t slot = nodes[child].edge_offset + i;
      if (edges[slot].hash != hashes[pos] || edges[slot].tier == Tier::Evicted) return;
      if (!on_slot(child, slot, pos)) return;
    }
    if (i < len) break;
    curr = child;
  }
}
}  // namespace

PrefixMatchResult RadixTree::MatchPrefix(std::span<const BlockHash> hashes, TimeNs now_ns,
                                         bool collect_pages) noexcept {
  PrefixMatchResult res;
  if (collect_pages) res.matched_pages.reserve(hashes.size());
  WalkTreePrefix(
      root_, nodes_, edges_, hashes,
      [&](uint32_t child) {
        nodes_[child].last_access_ns = now_ns;
        res.last_node = child;
      },
      [&](uint32_t, uint32_t slot, size_t) {
        ++res.matched_total;
        (edges_[slot].tier == Tier::HBM) ? ++res.hbm_hits : ++res.dram_hits;
        if (collect_pages) res.matched_pages.push_back(edges_[slot].page_id);
        return true;
      });
  return res;
}

uint32_t RadixTree::PromoteDramPrefix(std::span<const BlockHash> hashes, TimeNs now_ns,
                                      uint64_t page_bytes, uint64_t* out_demoted_bytes) {
  uint32_t promoted = 0;
  WalkTreePrefix(
      root_, nodes_, edges_, hashes,
      [&](uint32_t child) {
        protected_node_ = child;
        nodes_[child].last_access_ns = now_ns;
      },
      [&](uint32_t child, uint32_t slot, size_t) {
        if (edges_[slot].tier == Tier::DRAM && edges_[slot].pin_count == 0) {
          if (!EnsureHbmSlot(now_ns, page_bytes, out_demoted_bytes)) return false;
          const PageId hbm_id = allocator_.MigrateTier(edges_[slot].page_id, Tier::HBM);
          if (hbm_id == kInvalidPage) return false;
          edges_[slot].page_id = hbm_id;
          edges_[slot].tier = Tier::HBM;
          ++nodes_[child].hbm_blocks;
          --nodes_[child].dram_blocks;
          ++total_hbm_blocks_;
          --total_dram_blocks_;
          ++promoted;
        }
        return true;
      });
  protected_node_ = kNullNode;
  return promoted;
}

void RadixTree::PinPrefix(std::span<const BlockHash> hashes) noexcept {
  WalkTreePrefix(root_, nodes_, edges_, hashes, [](uint32_t) {},
                 [&](uint32_t child, uint32_t slot, size_t) {
                   if (edges_[slot].page_id != kInvalidPage) {
                     allocator_.Pin(edges_[slot].page_id);
                     ++edges_[slot].pin_count;
                     ++nodes_[child].pin_count;
                   }
                   return true;
                 });
}

void RadixTree::UnpinPrefix(std::span<const BlockHash> hashes) noexcept {
  WalkTreePrefix(root_, nodes_, edges_, hashes, [](uint32_t) {},
                 [&](uint32_t child, uint32_t slot, size_t) {
                   if (edges_[slot].pin_count > 0) {
                     allocator_.Unpin(edges_[slot].page_id);
                     --edges_[slot].pin_count;
                     if (nodes_[child].pin_count > 0) --nodes_[child].pin_count;
                   }
                   return true;
                 });
}

uint32_t RadixTree::SetSessionLease(std::span<const BlockHash> hashes, uint32_t session_id,
                                    TimeNs now_ns, TimeNs expected_return_ns,
                                    bool proactive_park_dram) {
  uint32_t parked = 0;
  const bool long_wait = proactive_park_dram && (expected_return_ns - now_ns > short_lease_ns_) &&
                         (allocator_.Capacity(Tier::DRAM) > 0);
  WalkTreePrefix(
      root_, nodes_, edges_, hashes,
      [&](uint32_t child) {
        nodes_[child].session_id = session_id;
        nodes_[child].lease_until_ns = std::max(nodes_[child].lease_until_ns, expected_return_ns);
      },
      [&](uint32_t child, uint32_t slot, size_t pos) {
        EdgeBlock& blk = edges_[slot];
        if (long_wait && pos >= 8U && blk.tier == Tier::HBM && blk.pin_count == 0 &&
            allocator_.GetMeta(blk.page_id).ref_count == 1U) {
          if (allocator_.FreeCount(Tier::DRAM) == 0) (void)EvictOneDramLeafBlock();
          if (allocator_.FreeCount(Tier::DRAM) > 0) {
            const PageId dram_id = allocator_.MigrateTier(blk.page_id, Tier::DRAM);
            if (dram_id != kInvalidPage) {
              blk.page_id = dram_id;
              blk.tier = Tier::DRAM;
              --nodes_[child].hbm_blocks;
              ++nodes_[child].dram_blocks;
              --total_hbm_blocks_;
              ++total_dram_blocks_;
              ++parked;
            }
          }
        }
        return true;
      });
  return parked;
}

}  // namespace kvsim
