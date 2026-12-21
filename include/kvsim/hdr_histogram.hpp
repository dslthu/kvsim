#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace kvsim {

// Fixed-bucket sub-logarithmic HDR latency histogram (microsecond resolution, O(1) record, 0 alloc).
class HdrHistogram {
 public:
  static constexpr uint32_t kSubBucketBits = 5;
  static constexpr uint32_t kSubBucketCount = 1U << kSubBucketBits;
  static constexpr uint32_t kHalfSubBuckets = kSubBucketCount >> 1U;
  static constexpr uint32_t kUnitMagBuckets = 42;
  static constexpr uint32_t kTotalBuckets = kSubBucketCount + kUnitMagBuckets * kHalfSubBuckets;

  constexpr HdrHistogram() noexcept = default;

  void Reset() noexcept {
    counts_.fill(0);
    total_count_ = 0;
    min_val_ = std::numeric_limits<uint64_t>::max();
    max_val_ = 0;
    sum_val_ = 0.0;
  }

  void Record(uint64_t value_us) noexcept {
    ++counts_[BucketIndex(value_us)];
    ++total_count_;
    min_val_ = std::min(min_val_, value_us);
    max_val_ = std::max(max_val_, value_us);
    sum_val_ += static_cast<double>(value_us);
  }

  void RecordUs(double value_us) noexcept {
    Record(static_cast<uint64_t>(std::llround(std::max(0.0, value_us))));
  }

  [[nodiscard]] uint64_t Count() const noexcept { return total_count_; }
  [[nodiscard]] uint64_t Min() const noexcept { return total_count_ == 0 ? 0 : min_val_; }
  [[nodiscard]] uint64_t Max() const noexcept { return total_count_ == 0 ? 0 : max_val_; }
  [[nodiscard]] double Mean() const noexcept {
    return total_count_ == 0 ? 0.0 : sum_val_ / static_cast<double>(total_count_);
  }

  [[nodiscard]] double Percentile(double p) const noexcept {
    if (total_count_ == 0) return 0.0;
    const double cp = std::clamp(p, 0.0, 100.0);
    if (cp >= 100.0) return static_cast<double>(max_val_);
    const uint64_t target = std::max<uint64_t>(
        1ULL, static_cast<uint64_t>(std::ceil((cp / 100.0) * static_cast<double>(total_count_))));
    uint64_t cum = 0;
    for (uint32_t i = 0; i < kTotalBuckets; ++i) {
      if (counts_[i] == 0) continue;
      if (cum + counts_[i] >= target) {
        const uint64_t lo = BucketLowerBound(i), hi = BucketUpperBound(i);
        const double frac = static_cast<double>(target - cum) / static_cast<double>(counts_[i]);
        return std::clamp(static_cast<double>(lo) + frac * static_cast<double>(hi - lo),
                          static_cast<double>(min_val_), static_cast<double>(max_val_));
      }
      cum += counts_[i];
    }
    return static_cast<double>(max_val_);
  }

  [[nodiscard]] double P50() const noexcept { return Percentile(50.0); }
  [[nodiscard]] double P95() const noexcept { return Percentile(95.0); }
  [[nodiscard]] double P99() const noexcept { return Percentile(99.0); }
  [[nodiscard]] double P999() const noexcept { return Percentile(99.9); }

 private:
  [[nodiscard]] static constexpr uint32_t BucketIndex(uint64_t val) noexcept {
    if (val < kSubBucketCount) return static_cast<uint32_t>(val);
    const uint32_t mag = static_cast<uint32_t>(std::bit_width(val)) - kSubBucketBits;
    if (mag > kUnitMagBuckets) return kTotalBuckets - 1U;
    const uint32_t sub = static_cast<uint32_t>((val >> (mag - 1U)) & (kSubBucketCount - 1U));
    return kSubBucketCount + (mag - 1U) * kHalfSubBuckets + (sub - kHalfSubBuckets);
  }
  [[nodiscard]] static constexpr uint64_t BucketLowerBound(uint32_t idx) noexcept {
    if (idx < kSubBucketCount) return idx;
    const uint32_t off = idx - kSubBucketCount, mag = (off / kHalfSubBuckets) + 1U;
    return (static_cast<uint64_t>(off % kHalfSubBuckets) + kHalfSubBuckets) << (mag - 1U);
  }
  [[nodiscard]] static constexpr uint64_t BucketUpperBound(uint32_t idx) noexcept {
    if (idx < kSubBucketCount) return idx;
    const uint32_t mag = ((idx - kSubBucketCount) / kHalfSubBuckets) + 1U;
    return BucketLowerBound(idx) + (1ULL << (mag - 1U)) - 1ULL;
  }

  std::array<uint64_t, kTotalBuckets> counts_{};
  uint64_t total_count_ = 0;
  uint64_t min_val_ = std::numeric_limits<uint64_t>::max();
  uint64_t max_val_ = 0;
  double sum_val_ = 0.0;
};

}  // namespace kvsim
