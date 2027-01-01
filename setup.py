from distutils.version import LooseVersion
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.develop import develop
from setuptools.command.install import install


BACKEND = os.environ.get("MUMAXPLUS_BACKEND", "CUDA").upper()
if BACKEND not in {"CUDA", "METAX"}:
    raise ValueError("MUMAXPLUS_BACKEND must be CUDA or METAX")
VARIANT = os.environ.get("MUMAXPLUS_VARIANT", "BASELINE").upper()
if VARIANT not in {"BASELINE", "V03", "V04", "V05", "V06", "V07", "V08", "V09", "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19", "V20", "V21"}:
    raise ValueError("MUMAXPLUS_VARIANT must be BASELINE, V03, V04, V05, V06, V07, V08, V09, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20 or V21")


def build_precisions():
    selected = os.environ.get("MUMAXPLUS_FP_PRECISION", "").upper()
    if not selected:
        return ("SINGLE", "DOUBLE")
    if selected in {"SINGLE", "1", "32"}:
        return ("SINGLE",)
    if selected in {"DOUBLE", "2", "64"}:
        return ("DOUBLE",)
    raise ValueError("MUMAXPLUS_FP_PRECISION must be SINGLE/1/32 or DOUBLE/2/64")


PRECISIONS = build_precisions()
BUILD_BASE = f"build/{BACKEND.lower()}/{VARIANT.lower()}/{'-'.join(PRECISIONS).lower()}"


class CMakeExtension(Extension):
    def __init__(self, precision, sourcedir=""):
        super().__init__(f"_mumaxpluscpp_{precision.lower()}", sources=[])
        self.precision = precision
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def run(self):
        try:
            out = subprocess.check_output(["cmake", "--version"])
        except OSError:
            raise RuntimeError(
                "CMake must be installed to build the following extensions: "
                + ", ".join(e.name for e in self.extensions)
            )

        if platform.system() == "Windows":
            cmake_version = LooseVersion(
                re.search(r"version\s*([\d.]+)", out.decode()).group(1)
            )
            if cmake_version < "3.1.0":
                raise RuntimeError("CMake >= 3.1.0 is required on Windows")

        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        # Even editable builds must link into a backend-specific directory.
        # Another backend's newer in-place binary can fool an incremental build.
        extdir = os.path.abspath(self.build_lib)
        cmake_args = [
            "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=" + extdir,
            "-DPYTHON_EXECUTABLE=" + sys.executable,
            f"-DMUMAXPLUS_BACKEND={BACKEND}",
            f"-DMUMAXPLUS_VARIANT={VARIANT}",
            f"-DMUMAX_MODULE_NAME={ext.name}",
            f"-DFP_PRECISION={ext.precision}",
        ]

        cfg = "Debug" if self.debug else "Release"
        build_args = ["--config", cfg]

        if platform.system() == "Windows":
            cmake_args += [
                "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{}={}".format(cfg.upper(), extdir)
            ]
            if sys.maxsize > 2**32:
                cmake_args += ["-A", "x64"]
            build_args += ["--", "/m"]
        else:
            cmake_args += ["-DCMAKE_BUILD_TYPE=" + cfg]
            build_args += ["--", "-j2"]

        env = os.environ.copy()
        env["CXXFLAGS"] = '{} -DVERSION_INFO=\\"{}\\"'.format(
            env.get("CXXFLAGS", ""), self.distribution.get_version()
        )
        build_temp = Path(self.build_temp) / ext.precision.lower()
        build_temp.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            ["cmake", ext.sourcedir] + cmake_args,
            cwd=build_temp,
            env=env,
        )
        targets = [ext.name]
        if BACKEND == "CUDA":
            targets.append("install")
        subprocess.check_call(
            ["cmake", "--build", ".", "--target"] + targets + build_args,
            cwd=build_temp,
        )
        if self.inplace:
            output = Path(self.get_ext_fullpath(ext.name))
            shutil.copy2(Path(extdir) / output.name, output)


def _install_precommit_hook():
    """Best-effort install of the pre-commit git hook after setup."""
    env = os.environ.copy()
    # Remove pip build-isolation leftovers so the pre-commit
    # subprocess can see the real environment's site-packages.
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)

    try:
        subprocess.run(
            [
                "pre-commit",
                "install",
                "--hook-type",
                "pre-commit",
            ],
            check=True,
            env=env,
        )
    except FileNotFoundError:
        print(
            "Note: 'pre-commit' executable not found; skipping git hook install. "
            "Make sure your conda env is active and includes pre-commit."
        )
    except subprocess.CalledProcessError:
        print("Warning: 'pre-commit install' failed; hook was not installed.")


class DevelopWithPreCommit(develop):
    def run(self):
        develop.run(self)
        _install_precommit_hook()


class InstallWithPreCommit(install):
    def run(self):
        install.run(self)
        _install_precommit_hook()


setup(
    long_description="",
    packages=find_packages(include=["mumaxplus", "mumaxplus.*"]),
    # Setuptools packages the entire build_lib directory, including stale files.
    options={"build": {"build_base": BUILD_BASE}},
    ext_modules=[CMakeExtension(precision) for precision in PRECISIONS],
    cmdclass=dict(
        build_ext=CMakeBuild,
        install=InstallWithPreCommit,
        develop=DevelopWithPreCommit,
    ),
    zip_safe=False,
)
