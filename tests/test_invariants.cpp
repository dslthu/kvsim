#ifdef KVSIM_USE_GTEST
#include <gtest/gtest.h>
#else
#include "minitest.hpp"
#endif

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "kvsim/compaction.hpp"
#include "kvsim/engine.hpp"
#include "kvsim/hdr_histogram.hpp"
#include "kvsim/page_allocator.hpp"
#include "kvsim/pcie_dma.hpp"
#include "kvsim/radix_tree.hpp"
#include "kvsim/roofline.hpp"

namespace kvsim {

// Invariant 1: Dual-tier Slab Page Conservation & Copy-on-Write Zero Leak.
TEST(PageAllocatorInvariant, ConservationAndCowZeroLeak) {
  SlabPageAllocator alloc(128, 256);
  ASSERT_TRUE(alloc.VerifyConservation());
  std::mt19937_64 rng(0xC0FFEE2026ULL);
  std::vector<PageId> live;

  for (int step = 0; step < 3000; ++step) {
    const uint64_t op = rng() % 5ULL;
    if ((op <= 1ULL || live.empty()) && live.size() < 240U) {
      const PageId id = alloc.Allocate((rng() & 1ULL) ? Tier::HBM : Tier::DRAM, Mix64(step));
      if (id != kInvalidPage) live.push_back(id);
    } else if (op == 2ULL) {
      const PageId shared = live[rng() % live.size()];
      alloc.Retain(shared);
      const PageId detached = alloc.CowDetach(shared, Mix64(0xABCDULL + step));
      if (detached != kInvalidPage) live.push_back(detached);
      else (void)alloc.Release(shared);
    } else if (op == 3ULL) {
      const size_t idx = rng() % live.size();
      if (alloc.GetMeta(live[idx]).ref_count == 1U) {
        const Tier dst = (alloc.GetMeta(live[idx]).tier == Tier::HBM) ? Tier::DRAM : Tier::HBM;
        const PageId moved = alloc.MigrateTier(live[idx], dst);
        if (moved != kInvalidPage) live[idx] = moved;
      }
    } else {
      const size_t idx = rng() % live.size();
      (void)alloc.Release(live[idx]);
      live[idx] = live.back();
      live.pop_back();
    }
    if (step % 250 == 0) ASSERT_TRUE(alloc.VerifyConservation());
  }
  for (PageId id : live) EXPECT_TRUE(alloc.Release(id));
  EXPECT_EQ(alloc.Used(Tier::HBM), 0U);
  EXPECT_EQ(alloc.Used(Tier::DRAM), 0U);
  EXPECT_TRUE(alloc.VerifyConservation());
}

// Invariant 2: RadixTree Pin Safety & Active-Path Protection under severe HBM churn.
TEST(RadixTreeInvariant, PinSafetyUnderEvictionPressure) {
  for (const EvictionPolicy pol : {EvictionPolicy::LRU, EvictionPolicy::SandboxLease}) {
    SlabPageAllocator alloc(32, pol == EvictionPolicy::LRU ? 0 : 64);
    RadixTree tree(alloc, pol);

    std::vector<BlockHash> pinned_seq(20);
    for (size_t i = 0; i < pinned_seq.size(); ++i) pinned_seq[i] = ChainBlockHash(0x1111ULL, i);
    ASSERT_EQ(tree.InsertPrefix(pinned_seq, 1, 1000, true, 4096), 20U);

    for (uint32_t wave = 0; wave < 10; ++wave) {
      std::vector<BlockHash> flood(12);
      for (size_t i = 0; i < flood.size(); ++i) flood[i] = ChainBlockHash(0x9000ULL + wave, i);
      (void)tree.InsertPrefix(flood, wave + 10U, 2000 + wave * 500, false, 4096);
      EXPECT_EQ(tree.MatchPrefix(pinned_seq, 3000 + wave * 500, false).hbm_hits, 20U);
      ASSERT_TRUE(alloc.VerifyConservation());
    }

    std::vector<BlockHash> second_pinned(12);
    for (size_t i = 0; i < 12; ++i) second_pinned[i] = ChainBlockHash(0x7777ULL, i);
    ASSERT_EQ(tree.InsertPrefix(second_pinned, 2, 9000, true, 4096), 12U);
    EXPECT_FALSE(tree.EvictOneHbmBlock(9500, 4096).has_value());

    tree.UnpinPrefix(second_pinned);
    tree.UnpinPrefix(pinned_seq);
    EXPECT_TRUE(tree.EvictOneHbmBlock(10000, 4096).has_value());

    std::vector<BlockHash> growing(6);
    for (size_t i = 0; i < growing.size(); ++i) growing[i] = ChainBlockHash(0x5555ULL, i);
    for (uint32_t turn = 0; turn < 30; ++turn) {
      for (uint32_t k = 0; k < 10; ++k) growing.push_back(ChainBlockHash(growing.back(), (turn << 8U) ^ k));
      (void)tree.InsertPrefix(growing, 77, 20000 + turn * 100, false, 4096);
      ASSERT_TRUE(alloc.VerifyConservation());
    }
  }
}

// Invariant 3: Page-Aligned Anchor Compaction Determinism vs Mid-History Prefix Invalidation.
TEST(CompactionInvariant, PageAlignedPrefixDeterminism) {
  ContextCompactor compactor(CompactionConfig{64U, 360U, 6144U, 3840U, 532U});
  std::vector<TurnSegment> turns;
  for (uint32_t t = 1; t <= 16; ++t) {
    turns.push_back({t, (t % 2U == 0U) ? StepPhase::Edit : StepPhase::Verify,
                     790U + (t * 29U) % 150U, Mix64(0x4242ULL + t)});
  }

  uint64_t naive_recomp = 0, aligned_recomp = 0;
  uint32_t naive_max_inv = 0;
  std::vector<BlockHash> prev_naive, prev_aligned, frozen_trunk;
  for (size_t k = 1; k <= turns.size(); ++k) {
    const std::span<const TurnSegment> slice(turns.data(), k);
    const auto r_naive = compactor.BuildTurnContext(CompactionMode::NaiveSummary, 0xABCDULL, slice, prev_naive);
    const auto r_a1 = compactor.BuildTurnContext(CompactionMode::PageAlignedAnchor, 0xABCDULL, slice, prev_aligned);
    const auto r_a2 = compactor.BuildTurnContext(CompactionMode::PageAlignedAnchor, 0xABCDULL, slice, prev_aligned);
    EXPECT_EQ(r_a1.block_hashes, r_a2.block_hashes);
    naive_recomp += r_naive.recomputed_tokens;
    aligned_recomp += r_a1.recomputed_tokens;
    naive_max_inv = std::max(naive_max_inv, r_naive.invalidated_pages);
    if (r_a1.compaction_count > 0) {
      if (frozen_trunk.empty()) {
        ASSERT_GE(r_a1.block_hashes.size(), 30U);
        frozen_trunk.assign(r_a1.block_hashes.begin(), r_a1.block_hashes.begin() + 30);
      } else {
        for (size_t p = 0; p < 30U; ++p) EXPECT_EQ(r_a1.block_hashes[p], frozen_trunk[p]);
      }
    }
    prev_naive = r_naive.block_hashes;
    prev_aligned = r_a1.block_hashes;
  }
  EXPECT_GT(naive_max_inv, 35U);
  EXPECT_GT(naive_recomp, aligned_recomp * 2ULL);
}

// Invariant 4: Full-Duplex PCIe Gen4/Gen5 Bandwidth Upper Bound.
TEST(PcieDmaInvariant, FullDuplexBandwidthUpperBound) {
  for (const HardwareSpec& hw : {HardwareSpec::H100_SXM5(), HardwareSpec::A100_SXM4()}) {
    PcieDmaEngine dma(hw);
    DmaTransferResult last_h2d{}, last_d2h{};
    for (uint32_t i = 0; i < 64; ++i) {
      const TimeNs sub = MsToNs(0.05 * i);
      last_h2d = dma.Submit(DmaDirection::H2D, i, 16ULL << 20U, sub, true);
      last_d2h = dma.Submit(DmaDirection::D2H, i, 16ULL << 20U, sub, false);
    }
    EXPECT_TRUE(dma.VerifyBandwidthBound());
    EXPECT_EQ(last_h2d.finish_ns, last_d2h.finish_ns);
    const double gbps = static_cast<double>(dma.TotalBytes(DmaDirection::H2D)) /
                        static_cast<double>(last_h2d.finish_ns);
    EXPECT_LE(gbps, hw.pcie_h2d_bw_gbps + 1e-6);
  }
}

// Invariant 5: EAGLE-3 Roofline Monotonic Backoff & Least-Squares calibrate() Fitting Accuracy.
TEST(RooflineInvariant, Eagle3MonotonicBackoffAndCalibrateFit) {
  RooflineModel rm(HardwareSpec::H100_SXM5(), ModelSpec::Qwen2_5_Coder_32B());
  uint32_t prev_k = 1000U, b1_k = 1U, b96_k = 100U;
  for (uint32_t b = 1; b <= 96; ++b) {
    const auto choice = rm.SelectOptimalEagleTree(b, static_cast<uint64_t>(b) * 2048ULL, 0, 0, 48.0);
    EXPECT_LE(choice.verify_nodes, prev_k);
    prev_k = choice.verify_nodes;
    if (b == 1U) b1_k = prev_k;
    if (b == 96U) b96_k = prev_k;
  }
  EXPECT_GE(b1_k, 12U);
  EXPECT_LE(b96_k, 4U);

  HardwareSpec truth_hw = HardwareSpec::H100_SXM5();
  truth_hw.compute_efficiency = 0.72;
  truth_hw.memory_efficiency = 0.85;
  truth_hw.kernel_launch_us = 17.5;
  RooflineModel truth(truth_hw, ModelSpec::Qwen2_5_Coder_32B());
  constexpr std::array<std::array<uint32_t, 4>, 12> cfgs = {{
      {0, 1, 4096, 1},   {0, 4, 16384, 1},  {0, 16, 49152, 1},  {0, 32, 65536, 1},
      {0, 48, 98304, 1}, {512, 0, 4096, 1}, {1024, 4, 16384, 2}, {2048, 0, 8192, 1},
      {2048, 16, 32768, 4}, {4096, 0, 16384, 1}, {6144, 0, 24576, 1}, {8192, 8, 32768, 4},
  }};
  std::vector<CalibrationSample> samples;
  for (size_t i = 0; i < cfgs.size(); ++i) {
    const BatchStepDescriptor d{cfgs[i][0] > 0 ? 1U : 0U, cfgs[i][0], 0ULL, cfgs[i][1],
                                cfgs[i][2], cfgs[i][2], 0U, cfgs[i][3]};
    const double jitter = 1.0 + 0.005 * std::sin(static_cast<double>(i) * 1.7);
    samples.push_back({cfgs[i][0], cfgs[i][1], cfgs[i][2], cfgs[i][3],
                       truth.EvaluateStep(d).total_step_us * jitter});
  }
  const CalibrationResult fit = rm.Calibrate(samples);
  EXPECT_NEAR(fit.compute_efficiency, 0.72, 0.02);
  EXPECT_NEAR(fit.memory_efficiency, 0.85, 0.02);
  EXPECT_GT(fit.r_squared, 0.999);
  EXPECT_LT(fit.mape_pct, 1.5);
}

TEST(SimulationEngineInvariant, DeterministicReplayAndConservation) {
  std::vector<TraceStep> mini;
  BlockHash rh = 0x1234ULL;
  std::vector<BlockHash> prefix;
  for (uint32_t p = 0; p < 32; ++p) {
    rh = ChainBlockHash(rh, p);
    prefix.push_back(rh);
  }
  for (uint32_t s = 0; s < 12; ++s) {
    auto bh = prefix;
    bh.push_back(ChainBlockHash(rh, 0x900ULL + s));
    mini.push_back({s + 1U, s / 3U, (s % 3U == 0U) ? -1 : static_cast<int64_t>(s), s % 3U, 0U,
                    StepPhase::Verify, (s / 3U) * 120.0, (s % 3U == 0U) ? 0.0 : 4200.0, 64U, 512U,
                    128U, std::move(bh)});
  }
  const SimMetrics m1 = SimulationEngine(EngineConfig{}).Run(mini);
  const SimMetrics m2 = SimulationEngine(EngineConfig{}).Run(mini);
  EXPECT_EQ(m1.completed_steps, 12ULL);
  EXPECT_TRUE(m1.page_conservation_ok && m1.pcie_bw_bound_ok);
  EXPECT_NEAR(m1.output_throughput_tok_s, m2.output_throughput_tok_s, 1e-9);
  EXPECT_EQ(m1.hbm_hit_pages, m2.hbm_hit_pages);
}

}  // namespace kvsim

#ifndef KVSIM_USE_GTEST
int main() {
  int passed = 0;
  for (const auto& tc : ::kvsim::minitest::Registry()) {
    const int before = ::kvsim::minitest::FailureCount();
    tc.fn();
    std::cout << ((::kvsim::minitest::FailureCount() == before) ? "[ PASS ] " : "[ FAIL ] ")
              << tc.name << "\n";
    if (::kvsim::minitest::FailureCount() == before) ++passed;
  }
  std::cout << "\nSummary: " << passed << " / " << ::kvsim::minitest::Registry().size()
            << " test suites passed.\n";
  return ::kvsim::minitest::FailureCount() == 0 ? 0 : 1;
}
#endif
