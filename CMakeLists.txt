cmake_minimum_required(VERSION 3.20)
project(usk LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  message(STATUS "No build type given — defaulting to Release (the sims are slow unoptimized)")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA is optional: headers are USK_HD-annotated; device builds happen on Linux rigs only.
option(USK_CUDA "Build CUDA device code" OFF)
if(USK_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
endif()

enable_testing()

foreach(t test_philox test_se3 test_l1_sim test_l2_sim test_vsa test_l4_demo test_adaptive_physics test_arm_adaptive test_arm_lab test_arm_teach test_arm3d test_arm3d_lab test_walker test_spatial_rne test_epistemic test_certificate test_skill_algebra test_curriculum test_corpus test_minting
          test_e2e_oneshot test_gauntlet test_screw)
  add_executable(${t} tests/${t}.cpp)
  target_include_directories(${t} PRIVATE include tests)
  add_test(NAME ${t} COMMAND ${t})
endforeach()
