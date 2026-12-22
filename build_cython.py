"""Build the Cython extension for _tumor_grid_inner_cy.

Usage:
    python build_cython.py build_ext --inplace
"""

import subprocess
import sys
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np


def _libomp_prefix() -> str:
    """Resolve the Homebrew libomp prefix (keg-only) for macOS OpenMP builds."""
    try:
        out = subprocess.run(
            ["brew", "--prefix", "libomp"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if out:
            return out
    except Exception:
        pass
    return "/opt/homebrew/opt/libomp"


include_dirs = [np.get_include()]

if sys.platform == "win32":
    compile_args = ['/O2', '/fp:fast', '/arch:AVX2', '/openmp']
    link_args = ['/LTCG']
elif sys.platform == "darwin":
    # Apple clang: OpenMP via Homebrew libomp (no -march=native, no -lmvec).
    omp = _libomp_prefix()
    compile_args = ['-O3', '-ffast-math', '-Xpreprocessor', '-fopenmp',
                    f'-I{omp}/include']
    link_args = [f'-L{omp}/lib', '-lomp', '-lm']
    include_dirs.append(f'{omp}/include')
else:
    compile_args = ['-O3', '-ffast-math', '-march=native', '-fopenmp']
    link_args = ['-fopenmp', '-lmvec', '-lm']

extensions = [
    Extension(
        "storm._tumor_grid_inner_cy",
        sources=["src/storm/_tumor_grid_inner_cy.pyx"],
        include_dirs=include_dirs,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )
]

setup(
    ext_modules=cythonize(extensions, compiler_directives={
        "boundscheck": False,
        "wraparound": False,
        "cdivision": True,
    }),
)
