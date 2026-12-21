#pragma once

#include <cstdint>
#include <vector>

#include "kvsim/types.hpp"

namespace kvsim {

enum class DmaDirection : uint8_t {
  H2D = 0,
  D2H = 1,
};

enum class PrefetchState : uint8_t {
  Idle = 0,
  ResidentHBM = 1,
  ParkedDRAM = 2,
  PrefetchQueued = 3,
  PrefetchInFlight = 4,
  ReadyHBM = 5,
};

struct DmaTransferResult {
  uint64_t transfer_id = 0;
  SeqId seq_id = 0;
  DmaDirection direction = DmaDirection::H2D;
  uint64_t bytes = 0;
  TimeNs submit_ns = 0;
  TimeNs start_ns = 0;
  TimeNs finish_ns = 0;
  bool is_prefetch = false;
};

// Full-duplex PCIe Gen4/Gen5 DMA queue model with independent H2D & D2H differential lanes
// and sandbox pre-return asynchronous prefetch state tracking.
class PcieDmaEngine {
 public:
  explicit PcieDmaEngine(const HardwareSpec& hw) noexcept;

  void Reset() noexcept;

  // Schedules a non-overlapping transfer on the corresponding unidirectional lane (H2D or D2H).
  DmaTransferResult Submit(DmaDirection dir, SeqId seq_id, uint64_t bytes, TimeNs submit_ns,
                           bool is_prefetch = false) noexcept;

  // State machine transitions for sleeping sandbox agent prefixes.
  [[nodiscard]] static constexpr PrefetchState AdvancePrefetchState(
      PrefetchState current, bool demoted_to_dram, bool prefetch_triggered,
      bool dma_completed) noexcept {
    if (dma_completed) return PrefetchState::ReadyHBM;
    if (prefetch_triggered &&
        (current == PrefetchState::ParkedDRAM || current == PrefetchState::PrefetchQueued)) {
      return PrefetchState::PrefetchInFlight;
    }
    if (demoted_to_dram) return PrefetchState::ParkedDRAM;
    return current;
  }

  [[nodiscard]] TimeNs ChannelFreeTimeNs(DmaDirection dir) const noexcept {
    return dir == DmaDirection::H2D ? h2d_free_at_ns_ : d2h_free_at_ns_;
  }
  [[nodiscard]] uint64_t TotalBytes(DmaDirection dir) const noexcept {
    return dir == DmaDirection::H2D ? h2d_total_bytes_ : d2h_total_bytes_;
  }
  [[nodiscard]] TimeNs TotalBusyNs(DmaDirection dir) const noexcept {
    return dir == DmaDirection::H2D ? h2d_busy_ns_ : d2h_busy_ns_;
  }

  // Verifies physical link bandwidth upper bound invariant on both H2D and D2H lanes.
  [[nodiscard]] bool VerifyBandwidthBound() const noexcept;
  [[nodiscard]] double EffectiveLinkUtilization(DmaDirection dir,
                                                TimeNs total_sim_ns) const noexcept;

 private:
  double h2d_bw_gbps_ = 56.0;
  double d2h_bw_gbps_ = 56.0;
  TimeNs setup_ns_ = 1500;

  uint64_t next_id_ = 1;
  TimeNs h2d_free_at_ns_ = 0;
  TimeNs d2h_free_at_ns_ = 0;
  TimeNs h2d_first_submit_ns_ = -1;
  TimeNs d2h_first_submit_ns_ = -1;
  TimeNs h2d_busy_ns_ = 0;
  TimeNs d2h_busy_ns_ = 0;
  uint64_t h2d_total_bytes_ = 0;
  uint64_t d2h_total_bytes_ = 0;
};

}  // namespace kvsim
