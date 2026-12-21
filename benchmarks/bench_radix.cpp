#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#include "kvsim/engine.hpp"
#include "kvsim/hdr_histogram.hpp"
#include "kvsim/page_allocator.hpp"
#include "kvsim/radix_tree.hpp"

namespace {
using namespace kvsim;
using Clock = std::chrono::steady_clock;

template <typename T>
inline void DoNotOptimize(const T& value) noexcept {
#if defined(__clang__) || defined(__GNUC__)
  asm volatile("" : : "r,m"(value) : "memory");
#else
  (void)value;
#endif
}
}  // namespace

int main(int argc, char** argv) {
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--quick") quick = true;
  }
  const size_t alloc_iters = quick ? 500'000ULL : 5'000'000ULL;
  const size_t radix_iters = quick ? 200'000ULL : 2'000'000ULL;
  const size_t engine_runs = quick ? 15ULL : 80ULL;

  double slab_ns = 0.0, cow_ns = 0.0, radix_64_ns = 0.0, radix_256_ns = 0.0, hdr_ns = 0.0;
  {
    SlabPageAllocator alloc(4096, 8192);
    const auto t0 = Clock::now();
    for (size_t i = 0; i < alloc_iters; ++i) {
      const PageId id = alloc.Allocate(Tier::HBM, static_cast<BlockHash>(i));
      DoNotOptimize(id);
      DoNotOptimize(alloc.Release(id));
    }
    slab_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() /
              static_cast<double>(alloc_iters);

    const PageId base = alloc.Allocate(Tier::HBM, 0x1234ULL);
    const auto t1 = Clock::now();
    for (size_t i = 0; i < alloc_iters; ++i) {
      alloc.Retain(base);
      const PageId clone = alloc.CowDetach(base, static_cast<BlockHash>(i));
      DoNotOptimize(clone);
      (void)alloc.Release(clone);
    }
    cow_ns = std::chrono::duration<double, std::nano>(Clock::now() - t1).count() /
             static_cast<double>(alloc_iters);
    (void)alloc.Release(base);
  }
  {
    SlabPageAllocator alloc(16384, 32768);
    RadixTree tree(alloc, EvictionPolicy::SandboxLease);
    std::vector<std::vector<BlockHash>> queries(16);
    BlockHash sh = 0x517cc1b727220a95ULL;
    std::vector<BlockHash> trunk(32);
    for (size_t p = 0; p < 32; ++p) trunk[p] = (sh = ChainBlockHash(sh, p + 1ULL));
    for (uint32_t s = 0; s < 16; ++s) {
      queries[s] = trunk;
      BlockHash cur = sh;
      for (uint32_t p = 32; p < 64; ++p) queries[s].push_back(cur = ChainBlockHash(cur, (s << 16U) ^ p));
      (void)tree.InsertPrefix(queries[s], s, s * 100, false, 4096);
    }
    std::vector<BlockHash> deep = queries[0];
    for (uint32_t p = 64; p < 256; ++p) deep.push_back(ChainBlockHash(deep.back(), 0x770000ULL + p));
    (void)tree.InsertPrefix(deep, 99, 5000, false, 4096);

    uint64_t acc = 0;
    const auto t0 = Clock::now();
    for (size_t i = 0; i < radix_iters; ++i) acc += tree.MatchPrefix(queries[i & 15U], i, false).hbm_hits;
    DoNotOptimize(acc);
    radix_64_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() /
                  static_cast<double>(radix_iters);

    const auto t1 = Clock::now();
    for (size_t i = 0; i < radix_iters; ++i) acc += tree.MatchPrefix(deep, static_cast<TimeNs>(i), false).hbm_hits;
    DoNotOptimize(acc);
    radix_256_ns = std::chrono::duration<double, std::nano>(Clock::now() - t1).count() /
                   static_cast<double>(radix_iters);
  }
  {
    HdrHistogram hist;
    const auto t0 = Clock::now();
    for (size_t i = 0; i < alloc_iters; ++i) hist.Record((i * 2654435761ULL) & 0xFFFFFULL);
    hdr_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() /
             static_cast<double>(alloc_iters);
    DoNotOptimize(hist.P99());
  }

  std::vector<TraceStep> wl;
  BlockHash sh = 0x99887766ULL;
  std::vector<BlockHash> sys(24);
  for (size_t p = 0; p < 24; ++p) sys[p] = (sh = ChainBlockHash(sh, p));
  uint64_t sid = 1;
  for (uint32_t sess = 0; sess < 20; ++sess) {
    auto h = sys;
    int64_t parent = -1;
    for (uint32_t turn = 0; turn < 16; ++turn) {
      for (uint32_t k = 0; k < 8; ++k) h.push_back(ChainBlockHash(h.back(), (sess << 16U) ^ (turn << 8U) ^ k));
      wl.push_back({sid, sess, parent, turn, 0U, StepPhase::Verify, sess * 95.0,
                    turn == 0 ? 0.0 : (800.0 + turn * 1150.0), 64U, 512U, 160U, h});
      parent = static_cast<int64_t>(sid++);
    }
  }
  SimulationEngine engine(EngineConfig{});
  (void)engine.Run(wl);
  uint64_t steps = 0, ticks = 0;
  const auto t0 = Clock::now();
  for (size_t r = 0; r < engine_runs; ++r) {
    const SimMetrics m = engine.Run(wl);
    steps += m.completed_steps;
    ticks += m.batch_iterations;
  }
  const double sec = std::chrono::duration<double>(Clock::now() - t0).count();

  std::cout << std::fixed << std::setprecision(2)
            << "=== kvsim Microbenchmark Suite ===\n"
            << "  Slab Alloc + Release (O(1) free-list) : " << slab_ns << " ns/op\n"
            << "  Slab CoW Fork + Release               : " << cow_ns << " ns/op\n"
            << "  RadixTree Prefix Lookup (64 pages)    : " << radix_64_ns << " ns/op\n"
            << "  RadixTree Prefix Lookup (256 pages)   : " << radix_256_ns << " ns/op\n"
            << "  HDR Histogram Record (O(1) bit_width) : " << hdr_ns << " ns/op\n"
            << "  Discrete-Event Engine Replay          : " << (static_cast<double>(steps) / sec)
            << " trace_steps/s (" << (static_cast<double>(ticks) / sec) << " batch_ticks/s)\n";
  return 0;
}
