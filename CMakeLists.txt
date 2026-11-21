cmake_minimum_required(VERSION 3.29)
project(henon_data LANGUAGES CXX)
set(GIT_HASH "unknown" CACHE STRING "Git revision passed by the justfile")
option(HENON_DATA_BUILD_APPS "Build the generator program" ON)
option(HENON_DATA_NATIVE "Tune code for the build CPU" ON)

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
# -ffp-contract=off is part of the numerical contract: the header code compiles in the consumer,
# and reproducible orbits depend on it.
if(HENON_DATA_NATIVE)
    # On this toolchain, native tuning changes speed only for quad_test.
    # With -ffp-contract=off and fast math disabled, the floating-point operations stay the same.
    target_compile_options(henon_data INTERFACE -march=native)
endif()
target_compile_options(henon_data INTERFACE -ffp-contract=off)

include(CTest)
if(BUILD_TESTING)
    find_package(OpenMP REQUIRED)
    find_package(Catch2 3 CONFIG REQUIRED)
    find_package(tomlplusplus CONFIG REQUIRED)
    find_package(Parquet CONFIG REQUIRED)

    add_executable(tests tests/test_smoke.cpp tests/test_henon.cpp tests/test_seed.cpp tests/test_orbit.cpp tests/test_lyapunov.cpp tests/test_analysis.cpp tests/test_config.cpp tests/test_generator.cpp)
    target_link_libraries(tests PRIVATE henon_data OpenMP::OpenMP_CXX Catch2::Catch2WithMain tomlplusplus::tomlplusplus Parquet::parquet_shared Arrow::arrow_shared)
    target_include_directories(tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/apps)
    target_compile_options(tests PRIVATE -Wall -Wextra -Wshadow)

    include(Catch)
    catch_discover_tests(tests)
endif()

if(HENON_DATA_BUILD_APPS)
    find_package(OpenMP REQUIRED)
    find_package(Parquet CONFIG REQUIRED)
    find_package(tomlplusplus CONFIG REQUIRED)
    add_executable(henon_gen apps/henon_gen.cpp)
    target_link_libraries(henon_gen PRIVATE henon_data OpenMP::OpenMP_CXX Parquet::parquet_shared Arrow::arrow_shared tomlplusplus::tomlplusplus)
    target_include_directories(henon_gen PRIVATE apps)
    target_compile_options(henon_gen PRIVATE -Wall -Wextra -Wshadow)
    target_compile_definitions(henon_gen PRIVATE HENON_GIT_HASH="${GIT_HASH}" HENON_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}" HENON_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

    add_executable(henon_point apps/henon_point.cpp)
    target_link_libraries(henon_point PRIVATE henon_data OpenMP::OpenMP_CXX Parquet::parquet_shared Arrow::arrow_shared tomlplusplus::tomlplusplus)
    target_include_directories(henon_point PRIVATE apps)
    target_compile_options(henon_point PRIVATE -Wall -Wextra -Wshadow)
    target_compile_definitions(henon_point PRIVATE HENON_GIT_HASH="${GIT_HASH}" HENON_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}" HENON_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
endif()
