#pragma once

#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace kvsim::minitest {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> cases;
  return cases;
}

inline int& FailureCount() {
  static int failures = 0;
  return failures;
}

struct Registrar {
  Registrar(const char* suite, const char* name, std::function<void()> fn) {
    Registry().push_back(TestCase{std::string(suite) + "." + std::string(name), std::move(fn)});
  }
};

}  // namespace kvsim::minitest

#define TEST(suite, name)                                                                 \
  static void kvsim_test_##suite##_##name();                                              \
  static ::kvsim::minitest::Registrar kvsim_reg_##suite##_##name(                         \
      #suite, #name, &kvsim_test_##suite##_##name);                                       \
  static void kvsim_test_##suite##_##name()

#define EXPECT_TRUE(cond)                                                                 \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::cerr << "  [FAIL] " << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE(" #cond    \
                << ")\n";                                                                 \
      ++::kvsim::minitest::FailureCount();                                                \
    }                                                                                     \
  } while (0)

#define ASSERT_TRUE(cond)                                                                 \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::cerr << "  [FATAL] " << __FILE__ << ":" << __LINE__ << " ASSERT_TRUE(" #cond   \
                << ")\n";                                                                 \
      ++::kvsim::minitest::FailureCount();                                                \
      return;                                                                             \
    }                                                                                     \
  } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))
#define EXPECT_EQ(a, b) EXPECT_TRUE((a) == (b))
#define EXPECT_LE(a, b) EXPECT_TRUE((a) <= (b))
#define EXPECT_GE(a, b) EXPECT_TRUE((a) >= (b))
#define EXPECT_GT(a, b) EXPECT_TRUE((a) > (b))
#define EXPECT_LT(a, b) EXPECT_TRUE((a) < (b))
#define ASSERT_EQ(a, b) ASSERT_TRUE((a) == (b))
#define ASSERT_GE(a, b) ASSERT_TRUE((a) >= (b))
#define EXPECT_NEAR(a, b, tol)                                                            \
  EXPECT_TRUE(std::abs(static_cast<double>(a) - static_cast<double>(b)) <= (tol))
