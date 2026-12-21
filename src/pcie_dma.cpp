#include "kvsim/pcie_dma.hpp"

#include <algorithm>
#include <cmath>

namespace kvsim {

PcieDmaEngine::PcieDmaEngine(const HardwareSpec& hw) noexcept
    : h2d_bw_gbps_(std::max(0.1, hw.pcie_h2d_bw_gbps)),
      d2h_bw_gbps_(std::max(0.1, hw.pcie_d2h_bw_gbps)),
      setup_ns_(UsToNs(std::max(0.0, hw.pcie_setup_us))) {}

void PcieDmaEngine::Reset() noexcept {
  next_id_ = 1;
  h2d_free_at_ns_ = d2h_free_at_ns_ = 0;
  h2d_first_submit_ns_ = d2h_first_submit_ns_ = -1;
  h2d_busy_ns_ = d2h_busy_ns_ = 0;
  h2d_total_bytes_ = d2h_total_bytes_ = 0;
}

DmaTransferResult PcieDmaEngine::Submit(DmaDirection dir, SeqId seq_id, uint64_t bytes,
                                        TimeNs submit_ns, bool is_prefetch) noexcept {
  const uint64_t id = next_id_++;
  if (bytes == 0) {
    return DmaTransferResult{id, seq_id, dir, 0ULL, submit_ns, submit_ns, submit_ns, is_prefetch};
  }
  const bool is_h2d = (dir == DmaDirection::H2D);
  const double bw = is_h2d ? h2d_bw_gbps_ : d2h_bw_gbps_;  // 1 GB/s == 1 byte/ns
  const TimeNs wire_ns = static_cast<TimeNs>(std::ceil(static_cast<double>(bytes) / bw));
  const TimeNs duration_ns = setup_ns_ + std::max<TimeNs>(1, wire_ns);

  TimeNs& first_sub = is_h2d ? h2d_first_submit_ns_ : d2h_first_submit_ns_;
  TimeNs& free_at = is_h2d ? h2d_free_at_ns_ : d2h_free_at_ns_;
  TimeNs& busy = is_h2d ? h2d_busy_ns_ : d2h_busy_ns_;
  uint64_t& total = is_h2d ? h2d_total_bytes_ : d2h_total_bytes_;

  if (first_sub < 0 || submit_ns < first_sub) first_sub = submit_ns;
  const TimeNs start = std::max(submit_ns, free_at);
  const TimeNs finish = start + duration_ns;
  free_at = finish;
  busy += duration_ns;
  total += bytes;
  return DmaTransferResult{id, seq_id, dir, bytes, submit_ns, start, finish, is_prefetch};
}

bool PcieDmaEngine::VerifyBandwidthBound() const noexcept {
  auto check_lane = [](uint64_t bytes, TimeNs first, TimeNs end, TimeNs busy, double cap_gbps) {
    if (bytes == 0) return true;
    const TimeNs span = end - first;
    if (span <= 0 || busy > span) return false;
    return (static_cast<double>(bytes) / static_cast<double>(span)) <= (cap_gbps + 1e-6);
  };
  return check_lane(h2d_total_bytes_, h2d_first_submit_ns_, h2d_free_at_ns_, h2d_busy_ns_,
                    h2d_bw_gbps_) &&
         check_lane(d2h_total_bytes_, d2h_first_submit_ns_, d2h_free_at_ns_, d2h_busy_ns_,
                    d2h_bw_gbps_);
}

double PcieDmaEngine::EffectiveLinkUtilization(DmaDirection dir, TimeNs total_sim_ns) const noexcept {
  if (total_sim_ns <= 0) return 0.0;
  const TimeNs busy = (dir == DmaDirection::H2D) ? h2d_busy_ns_ : d2h_busy_ns_;
  return std::clamp(static_cast<double>(busy) / static_cast<double>(total_sim_ns), 0.0, 1.0);
}

}  // namespace kvsim
