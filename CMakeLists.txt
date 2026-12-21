cmake_minimum_required(VERSION 3.20)
project(kvsim VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(KVSIM_ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(KVSIM_BUILD_TESTS "Build kvsim invariant unit tests" ON)
option(KVSIM_BUILD_BENCHMARKS "Build kvsim microbenchmarks" ON)
option(KVSIM_FETCH_GTEST "Fetch GoogleTest from GitHub when system GTest is unavailable" OFF)

add_library(kvsim_warnings INTERFACE)
if(MSVC)
  target_compile_options(kvsim_warnings INTERFACE /W4 /WX)
else()
  target_compile_options(kvsim_warnings INTERFACE
    -Wall
    -Wextra
    -Werror
    -Wpedantic
    -Wconversion
    -Wno-sign-conversion
  )
endif()

if(KVSIM_ENABLE_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(kvsim_core STATIC
  src/page_allocator.cpp
  src/radix_tree.cpp
  src/pcie_dma.cpp
  src/compaction.cpp
  src/roofline.cpp
  src/engine.cpp
)
target_include_directories(kvsim_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(kvsim_core PUBLIC kvsim_warnings)

add_executable(kvsim src/main.cpp)
target_link_libraries(kvsim PRIVATE kvsim_core)

if(KVSIM_BUILD_BENCHMARKS)
  add_executable(bench_radix benchmarks/bench_radix.cpp)
  target_link_libraries(bench_radix PRIVATE kvsim_core)
endif()

if(KVSIM_BUILD_TESTS)
  enable_testing()
  find_package(GTest QUIET)
  if(NOT GTest_FOUND AND KVSIM_FETCH_GTEST)
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    set(GTest_FOUND TRUE)
  endif()

  add_executable(kvsim_tests tests/test_invariants.cpp)
  target_link_libraries(kvsim_tests PRIVATE kvsim_core)
  if(GTest_FOUND)
    target_compile_definitions(kvsim_tests PRIVATE KVSIM_USE_GTEST=1)
    target_link_libraries(kvsim_tests PRIVATE GTest::gtest_main)
  else()
    target_include_directories(kvsim_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  endif()
  add_test(NAME kvsim_invariants COMMAND kvsim_tests)
endif()
