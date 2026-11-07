set shell := ["bash", "-c"]

build:
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD
    cmake --build build

test: build
    ctest --test-dir build --output-on-failure

clean:
    rm -rf build
