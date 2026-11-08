set shell := ["bash", "-c"]

build:
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD -DGIT_HASH=$(git describe --always --dirty 2>/dev/null || echo unknown)
    cmake --build build

test: build
    ctest --test-dir build --output-on-failure

gen cfg: build
    build/henon_gen configs/{{cfg}}.toml

test-fast: build
    build/tests "~[slow]"

clean:
    rm -rf build
