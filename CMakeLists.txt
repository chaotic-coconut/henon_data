cmake_minimum_required(VERSION 3.29)
project(henon_data LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(henon_data INTERFACE)
target_compile_features(henon_data INTERFACE cxx_std_20)
target_include_directories(henon_data INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(henon_data INTERFACE -march=native -ffp-contract=off -Wall -Wextra -Wshadow)

find_package(OpenMP REQUIRED)
find_package(Catch2 3 CONFIG REQUIRED)

add_executable(tests tests/test_smoke.cpp tests/test_henon.cpp tests/test_seed.cpp tests/test_orbit.cpp tests/test_lyapunov.cpp)
target_link_libraries(tests PRIVATE henon_data OpenMP::OpenMP_CXX Catch2::Catch2WithMain)

include(CTest)
include(Catch)
catch_discover_tests(tests)
