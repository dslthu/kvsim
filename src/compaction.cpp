#include "kvsim/compaction.hpp"

#include <algorithm>

namespace kvsim {

std::vector<BlockHash> ContextCompactor::HashTokenStream(
    uint32_t page_tokens, std::span<const uint64_t> token_fingerprints) {
  const uint32_t pt = std::max<uint32_t>(1U, page_tokens);
  const size_t full_pages = token_fingerprints.size() / pt;
  std::vector<BlockHash> hashes;
  hashes.reserve(full_pages);

  BlockHash running = 0x517cc1b727220a95ULL;
  for (size_t p = 0; p < full_pages; ++p) {
    uint64_t page_mix = 0x9e3779b97f4a7c15ULL;
    const size_t base = p * pt;
    for (uint32_t t = 0; t < pt; ++t) {
      page_mix = ChainBlockHash(page_mix, token_fingerprints[base + t]);
    }
    running = ChainBlockHash(running, page_mix);
    hashes.push_back(running);
  }
  return hashes;
}

CompactionResult ContextCompactor::BuildTurnContext(
    CompactionMode mode, uint64_t session_seed, std::span<const TurnSegment> turns,
    std::span<const BlockHash> previous_turn_hashes) const {
  const uint32_t pt = std::max<uint32_t>(1U, cfg_.page_size_tokens);
  std::vector<uint64_t> stream;
  stream.reserve(cfg_.trigger_tokens + 4096U);

  auto append_tokens = [&](uint64_t tag, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
      stream.push_back(Mix64(tag ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL)));
    }
  };

  uint32_t compactions = 0;

  if (mode == CompactionMode::None) {
    append_tokens(Mix64(session_seed ^ 0xA0C0ULL), cfg_.system_anchor_tokens);
    for (const auto& turn : turns) {
      append_tokens(Mix64(session_seed ^ turn.content_seed ^ (turn.turn_idx + 1U)),
                    turn.tokens);
    }
  } else if (mode == CompactionMode::NaiveSummary) {
    // Naive rolling mid-history summary: keeps raw (unaligned) system anchor, and once context
    // exceeds trigger_tokens, folds oldest turn(s) every turn into a rolling variable-length
    // summary right after the system prompt to cap context <= trigger_tokens. This shifts
    // surviving turns off page boundaries and mutates downstream chained BlockHashes every turn.
    std::vector<TurnSegment> active_turns;
    active_turns.reserve(turns.size());
    uint32_t summary_len = 0;
    uint64_t summary_digest = Mix64(session_seed ^ 0x55AAULL);

    for (const auto& turn : turns) {
      active_turns.push_back(turn);
      uint32_t cur_total = cfg_.system_anchor_tokens + summary_len;
      for (const auto& a : active_turns) cur_total += a.tokens;

      if (cur_total > cfg_.trigger_tokens && active_turns.size() > 2U) {
        ++compactions;
        summary_len = cfg_.summary_tokens + (compactions * 11U) % (pt - 3U);
        while (active_turns.size() > 2U) {
          uint32_t rem = cfg_.system_anchor_tokens + summary_len;
          for (const auto& a : active_turns) rem += a.tokens;
          if (rem <= cfg_.trigger_tokens) break;
          summary_digest = ChainBlockHash(summary_digest, active_turns.front().content_seed);
          active_turns.erase(active_turns.begin());
        }
      }
    }

    append_tokens(Mix64(session_seed ^ 0xA0C0ULL), cfg_.system_anchor_tokens);
    if (compactions > 0) {
      append_tokens(summary_digest, summary_len);
    }
    for (const auto& a : active_turns) {
      append_tokens(Mix64(session_seed ^ a.content_seed ^ (a.turn_idx + 1U)), a.tokens);
    }
  } else {
    // PageAlignedAnchor:
    //   1. Pads immutable system + repo anchor strictly to `page_size_tokens` boundary.
    //   2. Maintains an immutable, append-only frozen checkpoint prefix aligned to page grid
    //      (preserving 100% of prefix BlockHashes across compactions!), compacting only the
    //      expiring tail segment into fixed page-aligned milestone checkpoints.
    const uint32_t aligned_anchor =
        ((cfg_.system_anchor_tokens + pt - 1U) / pt) * pt;
    append_tokens(Mix64(session_seed ^ 0xA0C0ULL), aligned_anchor);

    // Keep an immutable frozen prefix trunk of early repo exploration turns (~45% of target)
    // aligned to page boundaries so those prefix KV pages never invalidate.
    const uint32_t frozen_budget = ((cfg_.target_tokens / 2U) / pt) * pt;
    uint32_t frozen_used = 0;
    size_t mutable_start_idx = 0;
    for (size_t i = 0; i < turns.size(); ++i) {
      const uint32_t aligned_turn = ((turns[i].tokens + pt - 1U) / pt) * pt;
      if (aligned_anchor + frozen_used + aligned_turn <= aligned_anchor + frozen_budget) {
        append_tokens(Mix64(session_seed ^ turns[i].content_seed ^ (turns[i].turn_idx + 1U)),
                      aligned_turn);
        frozen_used += aligned_turn;
        mutable_start_idx = i + 1U;
      } else {
        break;
      }
    }

    std::vector<TurnSegment> window;
    uint32_t checkpoint_tokens = 0;
    uint64_t checkpoint_digest = Mix64(session_seed ^ 0xCC77ULL);
    const uint32_t aligned_summary = ((cfg_.summary_tokens + pt - 1U) / pt) * pt;

    for (size_t i = mutable_start_idx; i < turns.size(); ++i) {
      window.push_back(turns[i]);
      uint32_t total = aligned_anchor + frozen_used + checkpoint_tokens;
      for (const auto& w : window) total += ((w.tokens + pt - 1U) / pt) * pt;

      if (total > cfg_.trigger_tokens && window.size() > 2U) {
        ++compactions;
        checkpoint_tokens = aligned_summary;
        while (window.size() > 2U) {
          uint32_t rem = aligned_anchor + frozen_used + checkpoint_tokens;
          for (const auto& w : window) rem += ((w.tokens + pt - 1U) / pt) * pt;
          if (rem <= cfg_.target_tokens) break;
          checkpoint_digest = ChainBlockHash(checkpoint_digest, window.front().content_seed);
          window.erase(window.begin());
        }
      }
    }

    if (checkpoint_tokens > 0) {
      append_tokens(checkpoint_digest, checkpoint_tokens);
    }
    for (const auto& w : window) {
      const uint32_t aligned_len = ((w.tokens + pt - 1U) / pt) * pt;
      append_tokens(Mix64(session_seed ^ w.content_seed ^ (w.turn_idx + 1U)), aligned_len);
    }
  }

  CompactionResult out;
  out.total_tokens = static_cast<uint32_t>(stream.size());
  out.block_hashes = HashTokenStream(pt, stream);
  out.compaction_count = compactions;

  const size_t common_limit = std::min(previous_turn_hashes.size(), out.block_hashes.size());
  uint32_t common_prefix = 0;
  for (; common_prefix < common_limit; ++common_prefix) {
    if (previous_turn_hashes[common_prefix] != out.block_hashes[common_prefix]) {
      break;
    }
  }
  out.preserved_prefix_pages = common_prefix;
  if (previous_turn_hashes.size() > common_prefix) {
    const size_t comparable = std::min(previous_turn_hashes.size(), out.block_hashes.size());
    out.invalidated_pages = static_cast<uint32_t>(comparable - common_prefix);
  }
  const uint32_t cached_tokens = common_prefix * pt;
  out.recomputed_tokens =
      (out.total_tokens > cached_tokens) ? (out.total_tokens - cached_tokens) : 0U;
  return out;
}

}  // namespace kvsim
