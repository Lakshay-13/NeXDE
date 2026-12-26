import sys

from setuptools import Extension, setup


flags = (["/O2", "/fp:strict", "/std:c++17"] if sys.platform == "win32" else
         ["-O3", "-ffp-contract=off", "-fno-fast-math", "-std=c++17"])
link_args = ["-framework", "Accelerate"] if sys.platform == "darwin" else []

setup(ext_modules=[Extension("nexde._cpu_jets", ["src/nexde/_cpu_jets.cpp"],
                             depends=["src/nexde/_native.hpp", "src/nexde/_lbfgs.hpp", "src/nexde/_native_linux.hpp",
                                      "src/nexde/_native_tensor.hpp"],
                             language="c++", extra_compile_args=flags,
                             libraries=["dl"] if sys.platform.startswith("linux") else [],
                             extra_link_args=link_args, optional=True)])
