"""Build the shared library (into src/omm) and the benchmark (into engine/build).

Uses $CXX, g++ or clang++ if available, otherwise the ziglang package.
"""

import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys

ENGINE = pathlib.Path(__file__).parent
PACKAGE = ENGINE.parent / "src" / "omm"
LIBRARY = {"win32": "_engine.dll", "darwin": "_engine.dylib"}.get(sys.platform, "_engine.so")


def compiler() -> list[str]:
    for name in (os.environ.get("CXX"), "g++", "clang++"):
        if name and shutil.which(name):
            return [name]
    if importlib.util.find_spec("ziglang"):
        return [sys.executable, "-m", "ziglang", "c++"]
    sys.exit("no C++ compiler found: install g++ or clang++, or `pip install ziglang`")


def main() -> None:
    flags = ["-std=c++20", "-O3", "-march=native", "-DNDEBUG", "-Wall", "-Wextra"]
    shared = ["-shared"] + ([] if sys.platform == "win32" else ["-fPIC"])
    out = ENGINE / "build"
    out.mkdir(exist_ok=True)
    benchmark = out / ("benchmark.exe" if sys.platform == "win32" else "benchmark")
    cxx = compiler()
    subprocess.run(
        [*cxx, *flags, *shared, str(ENGINE / "c_api.cpp"), "-o", str(out / LIBRARY)], check=True
    )
    shutil.copy2(out / LIBRARY, PACKAGE / LIBRARY)
    subprocess.run([*cxx, *flags, str(ENGINE / "benchmark.cpp"), "-o", str(benchmark)], check=True)
    print(f"built {PACKAGE / LIBRARY} and {benchmark}")


if __name__ == "__main__":
    main()
