"""Build script for optional native extensions."""

import warnings

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """Build native C++ kernels when a compiler is available; fall back otherwise."""

    def build_extensions(self):
        compiler_type = self.compiler.compiler_type
        for ext in self.extensions:
            if compiler_type == "msvc":
                ext.extra_compile_args = ["/O2", "/EHsc", "/fp:precise", "/std:c++17"]
            else:
                ext.extra_compile_args = ["-O3", "-std=c++17"]
        super().build_extensions()

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:  # noqa: BLE001 - optional accelerator fallback
            if getattr(ext, "optional", False):
                warnings.warn(
                    f"Skipping optional extension {ext.name} ({type(exc).__name__}: {exc}); "
                    "falling back to pure NumPy Chebyshev evaluator.",
                    stacklevel=2,
                )
            else:
                raise


extensions = [
    Extension(
        "neural_geometry._chebyshev",
        sources=["neural_geometry/_chebyshev.cpp"],
        language="c++",
        optional=True,
    ),
    Extension(
        "neural_geometry._adaptive",
        sources=["neural_geometry/_adaptive.cpp"],
        include_dirs=["cpp"],
        depends=["cpp/adaptive_field.hpp"],
        language="c++",
        optional=True,
    ),
    Extension(
        "neural_geometry._mesh_bvh",
        sources=["neural_geometry/_mesh_bvh.cpp"],
        language="c++",
        optional=True,
    ),
]

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": OptionalBuildExt},
)
