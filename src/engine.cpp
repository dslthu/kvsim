#include "kvsim/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace kvsim {

namespace {

enum class EventKind : uint8_t {
  StepArrival = 0,
  PrefetchTrigger = 1,
  PrefetchComplete = 2,
  ReactiveSwapComplete = 3,
  BatchStepComplete = 4,
};

struct SimEvent {
  TimeNs time_ns = 0;
  uint64_t seq_order = 0;
  EventKind kind = EventKind::StepArrival;
  uint64_t target_idx = 0;
  bool operator>(const SimEvent& o) const noexcept {
    return time_ns != o.time_ns ? (time_ns > o.time_ns) : (seq_order > o.seq_order);
  }
};

struct LiveSequence {
  TimeNs ready_ns = 0;
  uint32_t prompt_tokens = 0;
  uint32_t remaining_prefill_tokens = 0;
  uint32_t output_tokens = 0;
  double generated_tokens = 0.0;
  uint32_t pinned_prefix_len = 0;
  bool prefill_done = false;
  PrefetchState prefetch_state = PrefetchState::Idle;
  std::vector<BlockHash> effective_hashes;
};

std::string JsonStr(std::string_view line, std::string_view key) {
  const size_t k = line.find("\"" + std::string(key) + "\"");
  if (k == std::string_view::npos) return {};
  const size_t c = line.find(':', k), q1 = (c == std::string_view::npos) ? c : line.find('"', c + 1);
  if (q1 == std::string_view::npos) return {};
  const size_t q2 = line.find('"', q1 + 1);
  return (q2 == std::string_view::npos) ? std::string{} : std::string(line.substr(q1 + 1, q2 - q1 - 1));
}

double JsonNum(std::string_view line, std::string_view key, double fallback = 0.0) {
  const size_t k = line.find("\"" + std::string(key) + "\"");
  if (k == std::string_view::npos) return fallback;
  const size_t c = line.find(':', k);
  if (c == std::string_view::npos) return fallback;
  size_t s = c + 1;
  while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
  if (s >= line.size()) return fallback;
  char* end_ptr = nullptr;
  const std::string sub(line.substr(s, 48));
  const double v = std::strtod(sub.c_str(), &end_ptr);
  return (end_ptr != sub.c_str()) ? v : fallback;
}

std::vector<BlockHash> JsonHexArr(std::string_view line, std::string_view key) {
  std::vector<BlockHash> out;
  const size_t k = line.find("\"" + std::string(key) + "\"");
  if (k == std::string_view::npos) return out;
  const size_t lb = line.find('[', k), rb = (lb == std::string_view::npos) ? lb : line.find(']', lb);
  if (lb == std::string_view::npos || rb == std::string_view::npos || rb <= lb) return out;
  std::string_view body = line.substr(lb + 1, rb - lb - 1);
  for (size_t pos = 0; pos < body.size();) {
    const size_t q1 = body.find('"', pos);
    if (q1 == std::string_view::npos) break;
    const size_t q2 = body.find('"', q1 + 1);
    if (q2 == std::string_view::npos) break;
    out.push_back(std::strtoull(std::string(body.substr(q1 + 1, q2 - q1 - 1)).c_str(), nullptr, 0));
    pos = q2 + 1;
  }
  return out;
}

}  // namespace

SimulationEngine::SimulationEngine(EngineConfig cfg) : cfg_(std::move(cfg)) {
  cfg_.page_size_tokens = std::max(1U, cfg_.page_size_tokens);
  cfg_.compaction_cfg.page_size_tokens = cfg_.page_size_tokens;
}

std::vector<TraceStep> SimulationEngine::LoadTraceJsonl(const std::string& path) {
  std::ifstream in(path);
  if (!in.is_open()) throw std::runtime_error("Unable to open trace JSONL: " + path);
  std::vector<TraceStep> steps;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line.find('{') == std::string::npos) continue;
    steps.push_back(TraceStep{
        static_cast<uint64_t>(JsonNum(line, "step_id", 0.0)),
        static_cast<uint32_t>(JsonNum(line, "session_id", 0.0)),
        static_cast<int64_t>(JsonNum(line, "parent_step_id", -1.0)),
        static_cast<uint32_t>(JsonNum(line, "turn_idx", 0.0)),
        static_cast<uint32_t>(JsonNum(line, "branch_id", 0.0)),
        ParseStepPhase(JsonStr(line, "phase")),
        JsonNum(line, "arrival_ms", 0.0),
        JsonNum(line, "sandbox_wait_ms", 0.0),
        static_cast<uint32_t>(JsonNum(line, "page_tokens", 64.0)),
        static_cast<uint32_t>(JsonNum(line, "new_turn_tokens", 512.0)),
        static_cast<uint32_t>(JsonNum(line, "output_tokens", 192.0)),
        JsonHexArr(line, "block_hashes"),
    });
  }
  return steps;
}

SimMetrics SimulationEngine::Run(const std::vector<TraceStep>& trace) {
  SimMetrics metrics{};
  if (trace.empty()) return metrics;

  const uint32_t page_tokens = cfg_.page_size_tokens;
  const uint64_t page_bytes = cfg_.model.KvBytesPerPagePerRank(page_tokens);
  const uint64_t hbm_bytes = static_cast<uint64_t>(cfg_.hw.hbm_kv_pool_gb * (1ULL << 30U));
  const uint64_t dram_bytes = (cfg_.eviction_policy == EvictionPolicy::LRU)
                                  ? 0ULL
                                  : static_cast<uint64_t>(cfg_.hw.dram_kv_pool_gb * (1ULL << 30U));
  const uint32_t hbm_pages =
      static_cast<uint32_t>(std::max<uint64_t>(64ULL, hbm_bytes / std::max<uint64_t>(1ULL, page_bytes)));
  const uint32_t dram_pages = static_cast<uint32_t>(dram_bytes / std::max<uint64_t>(1ULL, page_bytes));

  SlabPageAllocator allocator(hbm_pages, dram_pages);
  RadixTree radix(allocator, cfg_.eviction_policy, MsToNs(cfg_.sandbox_short_lease_ms));
  PcieDmaEngine dma(cfg_.hw);
  RooflineModel roofline(cfg_.hw, cfg_.model);
  ContextCompactor compactor(cfg_.compaction_cfg);

  std::unordered_map<uint64_t, size_t> id_to_idx;
  id_to_idx.reserve(trace.size() * 2U);
  for (size_t i = 0; i < trace.size(); ++i) id_to_idx[trace[i].step_id] = i;

  std::vector<std::vector<size_t>> children(trace.size());
  std::vector<LiveSequence> seqs(trace.size());
  std::unordered_map<uint32_t, std::vector<TurnSegment>> sess_hist;
  std::unordered_map<uint32_t, std::vector<BlockHash>> sess_prev;

  for (size_t i = 0; i < trace.size(); ++i) {
    const TraceStep& st = trace[i];
    seqs[i].output_tokens = std::max(1U, st.output_tokens);
    if (cfg_.compaction_mode != CompactionMode::None && st.branch_id == 0) {
      auto& hist = sess_hist[st.session_id];
      hist.push_back({st.turn_idx, st.phase, st.new_turn_tokens,
                      Mix64((static_cast<uint64_t>(st.session_id) << 32U) ^ st.step_id)});
      auto& prev_h = sess_prev[st.session_id];
      const CompactionResult cr =
          compactor.BuildTurnContext(cfg_.compaction_mode, Mix64(st.session_id + 101ULL), hist, prev_h);
      seqs[i].effective_hashes = cr.block_hashes;
      seqs[i].prompt_tokens = cr.total_tokens;
      prev_h = cr.block_hashes;
    } else {
      seqs[i].effective_hashes = st.block_hashes;
      seqs[i].prompt_tokens = static_cast<uint32_t>(st.block_hashes.size()) * page_tokens;
    }
    if (st.parent_step_id >= 0) {
      auto it = id_to_idx.find(static_cast<uint64_t>(st.parent_step_id));
      if (it != id_to_idx.end() && it->second != i) children[it->second].push_back(i);
    }
  }

  std::priority_queue<SimEvent, std::vector<SimEvent>, std::greater<SimEvent>> pq;
  uint64_t order = 0;
  auto push_ev = [&](TimeNs t, EventKind k, uint64_t idx) { pq.push({t, order++, k, idx}); };

  for (size_t i = 0; i < trace.size(); ++i) {
    if (trace[i].parent_step_id < 0 ||
        id_to_idx.find(static_cast<uint64_t>(trace[i].parent_step_id)) == id_to_idx.end()) {
      push_ev(MsToNs(std::max(0.0, trace[i].arrival_ms)), EventKind::StepArrival, i);
    }
  }

  std::queue<size_t> ready_q;
  std::vector<size_t> active_batch;
  std::vector<std::pair<size_t, uint32_t>> in_flight_prefills;
  bool batch_running = false;
  double in_flight_accepted = 1.0, in_flight_step_us = 0.0;
  uint64_t eagle_steps = 0;
  double sum_eagle_k = 0.0, sum_accepted = 0.0;
  TimeNs sim_start_ns = -1, sim_end_ns = 0;

  auto schedule_batch = [&](TimeNs now_ns) {
    if (batch_running) return;
    while (!ready_q.empty() && active_batch.size() < cfg_.max_batch_seqs) {
      const size_t idx = ready_q.front();
      ready_q.pop();
      uint64_t demoted = 0;
      seqs[idx].pinned_prefix_len = radix.InsertPrefix(
          seqs[idx].effective_hashes, trace[idx].session_id, now_ns, true, page_bytes, &demoted);
      if (demoted > 0) (void)dma.Submit(DmaDirection::D2H, trace[idx].step_id, demoted, now_ns, false);
      active_batch.push_back(idx);
    }
    if (active_batch.empty()) return;

    in_flight_prefills.clear();
    uint32_t pf_budget = cfg_.max_prefill_chunk_tokens, pf_seqs = 0, pf_toks = 0, dec_seqs = 0;
    uint64_t pf_ctx = 0, dec_ctx = 0;
    for (size_t idx : active_batch) {
      const LiveSequence& ls = seqs[idx];
      if (!ls.prefill_done) {
        const uint32_t chunk = std::min(pf_budget, ls.remaining_prefill_tokens);
        if (chunk > 0) {
          in_flight_prefills.emplace_back(idx, chunk);
          pf_budget -= chunk;
          ++pf_seqs;
          pf_toks += chunk;
          pf_ctx += (ls.prompt_tokens - ls.remaining_prefill_tokens);
        }
      } else {
        ++dec_seqs;
        dec_ctx += ls.prompt_tokens + static_cast<uint64_t>(ls.generated_tokens);
      }
    }

    uint32_t eagle_d = 0, eagle_k = 1;
    if (dec_seqs > 0) {
      if (cfg_.eagle_mode == EagleMode::Static) {
        eagle_d = cfg_.static_eagle_depth;
        eagle_k = cfg_.static_eagle_nodes;
      } else if (cfg_.eagle_mode == EagleMode::RooflineDynamic) {
        const auto ch = roofline.SelectOptimalEagleTree(dec_seqs, dec_ctx, pf_toks, pf_ctx,
                                                        cfg_.eagle_tpot_slo_ms);
        eagle_d = ch.depth;
        eagle_k = ch.verify_nodes;
      }
    }

    const BatchStepDescriptor desc{
        pf_seqs, pf_toks, pf_ctx, dec_seqs, dec_ctx,
        static_cast<uint64_t>(radix.TotalHbmBlocks()) * page_tokens, eagle_d, eagle_k};
    const StepCostBreakdown cost = roofline.EvaluateStep(desc);
    in_flight_accepted = (dec_seqs > 0) ? cost.expected_accepted_tokens : 1.0;
    in_flight_step_us = std::max(1.0, cost.total_step_us);
    if (dec_seqs > 0) {
      ++eagle_steps;
      sum_eagle_k += eagle_k;
      sum_accepted += in_flight_accepted;
    }
    batch_running = true;
    ++metrics.batch_iterations;
    push_ev(now_ns + UsToNs(in_flight_step_us), EventKind::BatchStepComplete, 0);
  };

  while (!pq.empty()) {
    const SimEvent ev = pq.top();
    pq.pop();
    const TimeNs now_ns = ev.time_ns;
    if (sim_start_ns < 0) sim_start_ns = now_ns;
    sim_end_ns = std::max(sim_end_ns, now_ns);

    if (ev.kind == EventKind::StepArrival) {
      const size_t idx = static_cast<size_t>(ev.target_idx);
      LiveSequence& ls = seqs[idx];
      ls.ready_ns = now_ns;
      const PrefixMatchResult match = radix.MatchPrefix(ls.effective_hashes, now_ns, false);
      const uint32_t total_pages = static_cast<uint32_t>(ls.effective_hashes.size());
      metrics.total_prompt_pages += total_pages;
      metrics.hbm_hit_pages += match.hbm_hits;
      metrics.dram_hit_pages += match.dram_hits;
      metrics.miss_pages += (total_pages > match.matched_total) ? (total_pages - match.matched_total) : 0U;
      if (trace[idx].parent_step_id >= 0 && trace[idx].sandbox_wait_ms > 0.0) {
        metrics.post_sandbox_prompt_pages += total_pages;
        metrics.post_sandbox_hbm_hit_pages += match.hbm_hits;
      }
      if (ls.prefetch_state == PrefetchState::ReadyHBM) metrics.prefetched_hit_pages += match.hbm_hits;

      const uint32_t cached_p =
          (cfg_.eviction_policy == EvictionPolicy::LRU) ? match.hbm_hits : match.matched_total;
      const uint32_t cached_tok = std::min(ls.prompt_tokens, cached_p * page_tokens);
      ls.remaining_prefill_tokens = std::max(page_tokens / 2U, ls.prompt_tokens - cached_tok);
      metrics.total_prompt_tokens += ls.prompt_tokens;
      metrics.effective_prefill_tokens += ls.remaining_prefill_tokens;

      if (match.dram_hits > 0 && cfg_.eviction_policy != EvictionPolicy::LRU) {
        const auto xfer = dma.Submit(DmaDirection::H2D, trace[idx].step_id,
                                     static_cast<uint64_t>(match.dram_hits) * page_bytes, now_ns, false);
        push_ev(xfer.finish_ns, EventKind::ReactiveSwapComplete, idx);
      } else {
        ready_q.push(idx);
        schedule_batch(now_ns);
      }
    } else if (ev.kind == EventKind::PrefetchTrigger) {
      const size_t cidx = static_cast<size_t>(ev.target_idx);
      const PrefixMatchResult match = radix.MatchPrefix(seqs[cidx].effective_hashes, now_ns, false);
      if (match.dram_hits > 0) {
        seqs[cidx].prefetch_state =
            PcieDmaEngine::AdvancePrefetchState(seqs[cidx].prefetch_state, false, true, false);
        const auto xfer = dma.Submit(DmaDirection::H2D, trace[cidx].step_id,
                                     static_cast<uint64_t>(match.dram_hits) * page_bytes, now_ns, true);
        push_ev(xfer.finish_ns, EventKind::PrefetchComplete, cidx);
      }
    } else if (ev.kind == EventKind::PrefetchComplete || ev.kind == EventKind::ReactiveSwapComplete) {
      const size_t idx = static_cast<size_t>(ev.target_idx);
      uint64_t demoted = 0;
      (void)radix.PromoteDramPrefix(seqs[idx].effective_hashes, now_ns, page_bytes, &demoted);
      if (demoted > 0) (void)dma.Submit(DmaDirection::D2H, trace[idx].step_id, demoted, now_ns, false);
      if (ev.kind == EventKind::PrefetchComplete) {
        seqs[idx].prefetch_state =
            PcieDmaEngine::AdvancePrefetchState(seqs[idx].prefetch_state, false, false, true);
      } else {
        ready_q.push(idx);
        schedule_batch(now_ns);
      }
    } else if (ev.kind == EventKind::BatchStepComplete) {
      batch_running = false;
      const double step_tpot_us = in_flight_step_us / std::max(1.0, in_flight_accepted);
      for (size_t idx : active_batch) {
        if (seqs[idx].prefill_done) {
          seqs[idx].generated_tokens += in_flight_accepted;
          metrics.tpot_us.RecordUs(step_tpot_us);
        }
      }
      for (const auto& [idx, chunk] : in_flight_prefills) {
        LiveSequence& ls = seqs[idx];
        ls.remaining_prefill_tokens =
            (ls.remaining_prefill_tokens > chunk) ? (ls.remaining_prefill_tokens - chunk) : 0U;
        if (ls.remaining_prefill_tokens == 0) {
          ls.prefill_done = true;
          ls.generated_tokens += 1.0;
          const double ttft = NsToUs(now_ns - ls.ready_ns);
          metrics.ttft_us.RecordUs(ttft);
          if (trace[idx].parent_step_id >= 0 && trace[idx].sandbox_wait_ms > 0.0) {
            metrics.post_sandbox_ttft_us.RecordUs(ttft);
          }
        }
      }

      std::vector<size_t> survivors;
      survivors.reserve(active_batch.size());
      for (size_t idx : active_batch) {
        LiveSequence& ls = seqs[idx];
        if (!ls.prefill_done || ls.generated_tokens < static_cast<double>(ls.output_tokens)) {
          survivors.push_back(idx);
          continue;
        }
        ++metrics.completed_steps;
        metrics.total_output_tokens += ls.output_tokens;
        if (ls.pinned_prefix_len > 0) {
          radix.UnpinPrefix(std::span<const BlockHash>(ls.effective_hashes).subspan(0, ls.pinned_prefix_len));
          ls.pinned_prefix_len = 0;
        }
        std::vector<BlockHash> full_conv = ls.effective_hashes;
        BlockHash th = full_conv.empty() ? Mix64(trace[idx].step_id + 17ULL) : full_conv.back();
        for (uint32_t p = 0; p < (ls.output_tokens / page_tokens); ++p) {
          th = ChainBlockHash(th, (trace[idx].step_id << 12U) ^ (p + 0xBEEFULL));
          full_conv.push_back(th);
        }
        uint64_t demoted = 0;
        (void)radix.InsertPrefix(full_conv, trace[idx].session_id, now_ns, false, page_bytes, &demoted);
        if (demoted > 0) (void)dma.Submit(DmaDirection::D2H, trace[idx].step_id, demoted, now_ns, false);

        for (size_t cidx : children[idx]) {
          const double wait_ms = std::max(0.0, trace[cidx].sandbox_wait_ms);
          const TimeNs ret_ns = now_ns + MsToNs(wait_ms);
          push_ev(ret_ns, EventKind::StepArrival, cidx);
          if (cfg_.eviction_policy == EvictionPolicy::SandboxLease && wait_ms > 0.0) {
            const uint32_t parked = radix.SetSessionLease(
                seqs[cidx].effective_hashes, trace[cidx].session_id, now_ns, ret_ns, true);
            if (parked > 0) {
              seqs[cidx].prefetch_state =
                  PcieDmaEngine::AdvancePrefetchState(PrefetchState::ResidentHBM, true, false, false);
              (void)dma.Submit(DmaDirection::D2H, trace[idx].step_id,
                               static_cast<uint64_t>(parked) * page_bytes, now_ns, false);
            }
            const TimeNs lead_ns = MsToNs(cfg_.prefetch_lead_ms);
            if (ret_ns > now_ns + lead_ns) push_ev(ret_ns - lead_ns, EventKind::PrefetchTrigger, cidx);
          }
        }
      }
      active_batch.swap(survivors);
      schedule_batch(now_ns);
    }
  }

  const TimeNs elapsed_ns = std::max<TimeNs>(1, sim_end_ns - std::max<TimeNs>(0, sim_start_ns));
  metrics.sim_duration_ms = NsToMs(elapsed_ns);
  metrics.output_throughput_tok_s = static_cast<double>(metrics.total_output_tokens) / NsToSec(elapsed_ns);
  if (metrics.total_prompt_pages > 0) {
    metrics.hbm_hit_rate =
        static_cast<double>(metrics.hbm_hit_pages) / static_cast<double>(metrics.total_prompt_pages);
    const uint64_t eff = (cfg_.eviction_policy == EvictionPolicy::LRU)
                             ? metrics.hbm_hit_pages
                             : (metrics.hbm_hit_pages + metrics.dram_hit_pages);
    metrics.effective_cache_hit_rate =
        static_cast<double>(eff) / static_cast<double>(metrics.total_prompt_pages);
  }
  if (metrics.post_sandbox_prompt_pages > 0) {
    metrics.post_sandbox_hbm_hit_rate = static_cast<double>(metrics.post_sandbox_hbm_hit_pages) /
                                        static_cast<double>(metrics.post_sandbox_prompt_pages);
  }
  if (eagle_steps > 0) {
    metrics.mean_eagle_nodes = sum_eagle_k / static_cast<double>(eagle_steps);
    metrics.mean_accepted_tokens = sum_accepted / static_cast<double>(eagle_steps);
  }
  metrics.pcie_h2d_bytes = dma.TotalBytes(DmaDirection::H2D);
  metrics.pcie_d2h_bytes = dma.TotalBytes(DmaDirection::D2H);
  metrics.page_conservation_ok = allocator.VerifyConservation();
  metrics.pcie_bw_bound_ok = dma.VerifyBandwidthBound();
  return metrics;
}

}  // namespace kvsim
