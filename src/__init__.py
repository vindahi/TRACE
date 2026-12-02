"""Skill-EvoMedVQA package."""

from ._cuda_bootstrap import preload_cuda_libraries

preload_cuda_libraries()

__all__ = ["__version__"]

__version__ = "0.1.0"
