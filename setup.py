from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


def _source_revision() -> str:
    root = Path(__file__).resolve().parent
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True,
                stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    # A wheel built from the source distribution has no Git checkout.
    recorded = root / "curator" / "_revision.txt"
    if recorded.is_file():
        value = recorded.read_text(encoding="utf-8").strip()
        if value:
            return value
    return os.environ.get("CURATOR_GIT_COMMIT", "")


def _write_revision(destination: Path) -> None:
    revision = _source_revision()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # setuptools can use hard links when constructing a release tree.
    destination.unlink(missing_ok=True)
    destination.write_text(revision + "\n", encoding="utf-8")


class SourceDistribution(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        _write_revision(Path(base_dir) / "curator" / "_revision.txt")


class BuildPy(build_py):
    """Keep the source revision available after installation from a wheel."""

    def run(self):
        super().run()
        _write_revision(Path(self.build_lib) / "curator" / "_revision.txt")


class BuildExt(build_ext):
    """Apply compiler-specific C++17 flags to native extensions."""

    def build_extensions(self) -> None:
        # The native half-list must use the same rounding as Torch's
        # separate multiplies and sums for periodic wraps and distance ties.
        compiler = self.compiler.compiler_type
        if compiler == "msvc":
            compile_args = ["/std:c++17", "/O2", "/EHsc", "/fp:strict"]
            link_args = []
        elif compiler in {"unix", "mingw32", "cygwin"}:
            compile_args = ["-std=c++17", "-O3", "-ffp-contract=off"]
            link_args = []
            if sys.platform.startswith("linux"):
                compile_args.append("-pthread")
                link_args.append("-pthread")
        else:
            raise RuntimeError(f"Unsupported C++ compiler: {compiler}")

        for extension in self.extensions:
            extension.extra_compile_args = [
                *(extension.extra_compile_args or []),
                *compile_args,
            ]
            extension.extra_link_args = [
                *(extension.extra_link_args or []),
                *link_args,
            ]
        super().build_extensions()


setup(
    ext_modules=[
        Extension(
            "curator.native._neighbors",
            sources=["curator/native/neighbors/neighbors.cpp"],
            depends=["curator/native/neighbors/cpu_search.h", "curator/native/neighbors/csr.h"],
            language="c++",
        )
    ],
    cmdclass={"build_ext": BuildExt, "build_py": BuildPy, "sdist": SourceDistribution},
)
