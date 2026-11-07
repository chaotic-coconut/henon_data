#include <catch2/catch_test_macros.hpp>

TEST_CASE("OpenMP reduction sums 1 through 1000") {
    int sum = 0;
#pragma omp parallel for reduction(+:sum)
    for (int i = 1; i <= 1000; ++i) {
        sum += i;
    }
    REQUIRE(sum == 500500);
}
