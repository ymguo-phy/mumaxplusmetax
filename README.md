<!-- markdownlint-disable MD028 MD033 MD034 -->

# mumax⁺

**MuMax+ MetaX** · Independent port of [mumax/plus](https://github.com/mumax/plus) to the MetaX MXMACA stack. Retains the CUDA reference and the upstream GPL license. No affiliation with the upstream developers or MetaX is implied.

[中文构建和验证指南](METAX.md) · [Change log](CHANGELOG.md) · [V0.5 reference](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.5-frozen)

V21 times complete, fixed Dormand–Prince steps to choose between full, component and half-component plane batches on eligible 3D magnets. FP32 eight-layer field and step choices are independent. Build with `MUMAXPLUS_VARIANT=V21`. See the [development report](reports/v0.21/MuMaxPlus-MetaX-v0.21.pdf), [offline HTML with job estimates](https://raw.githubusercontent.com/ymguo-phy/mumaxplusmetax/metax-v0.21/reports/v0.21/MuMaxPlus-MetaX-v0.21.html), [roadmap](reports/v0.21/MuMaxPlus-MetaX-v0.21-Roadmap.png), [measurements](test/metax/results/v0.21/) and [frozen V20](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.20-frozen).

V20 fuses FP32 fixed-step film updates, benchmarks both eight-layer layouts and rechecks stale FFT choices on disk. Build with `MUMAXPLUS_VARIANT=V20`. Read the [development report](reports/v0.20/MuMaxPlus-MetaX-v0.20.pdf), download the [offline HTML](https://raw.githubusercontent.com/ymguo-phy/mumaxplusmetax/metax-v0.20/reports/v0.20/MuMaxPlus-MetaX-v0.20.html) or browse the [roadmap](reports/v0.20/MuMaxPlus-MetaX-v0.20-Roadmap.png), [measurements](test/metax/results/v0.20/) and [frozen V19](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.19-frozen).

V19 persists validated FFT operator choices between processes, shares FP32 plans and work areas, and measures two fused kernel layouts on eight-layer grids. Build with `MUMAXPLUS_VARIANT=V19`. See the [guide](METAX.md), [report](reports/v0.19/MuMaxPlus-MetaX-v0.19.pdf), [cold and warm measurements](test/metax/results/v0.19/fft-cache.csv) and [frozen V18](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.18-frozen).

V18 fuses the 24- and 32-point outer transforms with the demagnetizing tensor product, extending the existing eight-layer kernel to 12 and 16 layers. FP64 plane transforms can share the native FFT work area. Build with `MUMAXPLUS_VARIANT=V18`. See the [guide](METAX.md), [report](reports/v0.18/MuMaxPlus-MetaX-v0.18.pdf), [operator comparisons](test/metax/results/v0.18/operator-pairs.csv) and [frozen V17](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.17-frozen).

V17 benchmarks regular-grid FFT decompositions against native multidimensional transforms. It batches occupied planes, supports tiled and strided outer transforms, and fuses the 16-point transform with the demag tensor product for eight-layer volumes. Set `MUMAXPLUS_VARIANT=V17`. See the [build guide](METAX.md), [report](reports/v0.17/MuMaxPlus-MetaX-v0.17.pdf), [paired measurements](test/metax/results/v0.17/) and [frozen V16](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.16-frozen).

V16 reuses compatible FP64 FFT plans, spectra and work areas across live models. It benchmarks three-dimensional convolution grids and caches the selected dimensions. Set `MUMAXPLUS_VARIANT=V16`. See the [build guide](METAX.md), [development report](reports/v0.16/MuMaxPlus-MetaX-v0.16.pdf), [measurements and checks](test/metax/results/v0.16/) and [frozen V15](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.15-frozen).

V15 optimizes full 3D Runge–Kutta steps, combines uniform exchange with demagnetization and LLG torque, and records five GPU event intervals around each FFT convolution. Set `MUMAXPLUS_VARIANT=V15`. See the [build and profiling guide](METAX.md), [development report](reports/v0.15/MuMaxPlus-MetaX-v0.15.pdf), [film study](reports/v0.15/MuMaxPlus-MetaX-v0.15-film.pdf), [reproducible data](test/metax/results/v0.15/) and [frozen V14](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.14-frozen).

V14 reuses FFT grid measurements across processes, varies the search budget by precision and accelerates 3D demagnetization. Build with `MUMAXPLUS_VARIANT=V14` for the [V13 and V14 comparison](METAX.md). See the [development report](reports/v0.14/MuMaxPlus-MetaX-v0.14.pdf), [C550 and CUDA data](test/metax/results/v0.14/) and [frozen V13](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.13-frozen).

V13 measures FFT grids for irregular open films and fuses demagnetization cropping with LLG torque when the demagnetizing field is the last term. Select `MUMAXPLUS_VARIANT=V13` for the [paired V12 and V13 protocol](METAX.md). The [frozen V12 source](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.12-frozen) remains available.

[V0.13 中文开发报告（PDF）](reports/v0.13/MuMaxPlus-MetaX-v0.13.pdf) · [LaTeX source](reports/v0.13/MuMaxPlus-MetaX-v0.13.tex) · [C550 and CUDA timings](test/metax/results/v0.13/timings.csv) · [First-use costs](test/metax/results/v0.13/break-even.csv) · [Independent switches](test/metax/results/v0.13/diagnostics.csv)

V12 uses real tensor coefficients for open, same-grid demagnetization with the default kernel parameters. It reuses the three-component FFT plan during setup and exploits reflection symmetry in the far field. Set `MUMAXPLUS_VARIANT=V12` to run [paired V11 and V12 tests](METAX.md). The [frozen V11 source](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.11-frozen) remains available.

[V0.12 中文开发报告（PDF）](reports/v0.12/MuMaxPlus-MetaX-v0.12.pdf) · [LaTeX source](reports/v0.12/MuMaxPlus-MetaX-v0.12.tex) · [C550 and CUDA measurements](test/metax/results/v0.12/) · [CUDA kernel timings](test/metax/results/v0.12/matrix.csv)

V11 defers FFT plans until the field is needed, uses one-dimensional plans for rows, and fuses the cropped demagnetizing field into the effective field. V11 defaults to smooth film padding on MetaX. Select `MUMAXPLUS_VARIANT=V11` for the [V10 vs V11 protocol](METAX.md). The [frozen V10 source](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.10-frozen) remains available.

[V0.11 中文开发报告（PDF）](reports/v0.11/MuMaxPlus-MetaX-v0.11.pdf) · [LaTeX source](reports/v0.11/MuMaxPlus-MetaX-v0.11.tex) · [C550 and CUDA measurements](test/metax/results/v0.11/)

V10 adds a four-neighbor exchange kernel for uniform ferromagnetic films and fuses the world bias when the summation order permits it. Set `MUMAXPLUS_VARIANT=V10` to opt in. Direct builds still default to BASELINE. The verification script now compares V09 and V10 by default.

[中文开发报告（PDF）](reports/v0.10/MuMaxPlus-MetaX-v0.10.pdf) · [LaTeX source](reports/v0.10/MuMaxPlus-MetaX-v0.10.tex) · [CUDA measurements](test/metax/results/v0.10/) · [V0.9 reference](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.9-frozen)

**Hardware status** — On a single C550, V12 passed 186 tests per precision and V11 passed 171, plus the isolated 524,288-point convolution in each build. For a 512×256 film, construction through first evaluation was 1.704× faster in FP32 and 1.630× faster in FP64. Full steps were 1.015× and 1.019× faster. The 513×257 FP64 step was 0.996× and the bias-only FP64 control was 0.951×. See the [timings by case and round](test/metax/results/v0.12/timings.csv). The independent CUDA matrix timings apply only to the RTX 5070 Ti.

```bash
git clone --recurse-submodules https://github.com/ymguo-phy/mumaxplusmetax.git
cd mumaxplusmetax
# Linux, full MXMACA SDK, C++17, CMake >= 3.24, Make or Ninja
MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V12 bash test/metax/check.sh probe
# With the Python and SDK dependencies listed in METAX.md
MUMAXPLUS_BACKEND=METAX MUMAXPLUS_VARIANT=V12 bash test/metax/verify.sh
```

## Upstream project

A versatile and extensible GPU-accelerated micromagnetic simulator written in C++ and CUDA with a Python interface. This project is in development alongside [mumax³](https://github.com/mumax/3).
If you have any questions, feel free to use the [mumax⁺ GitHub Discussions](https://github.com/mumax/plus/discussions).

**Installation instructions, documentation, tutorials and examples can be found on the [mumax⁺ website](https://mumax.github.io/plus/).**

## Paper

mumax⁺ is described in the following paper:
> mumax+: extensible GPU-accelerated micromagnetics and beyond
>
> https://www.nature.com/articles/s41524-025-01893-y

Please cite this paper if you would like to cite mumax⁺.
All demonstrations in the paper were simulated using version [v1.1.0](https://github.com/mumax/plus/tree/v1.1.0) of the code. The scripts used to generate the data can be found in the [paper2025 directory](https://github.com/mumax/plus/tree/paper2025/paper2025) under the [paper2025 tag](https://github.com/mumax/plus/tree/paper2025).

## Installation

See [INSTALL.md](INSTALL.md) or the [mumax⁺ website](https://mumax.github.io/plus/install.html) for full instructions, covering the 3 main ways you can run/install mumax⁺:

- online through [Google Colab](https://colab.research.google.com/github/mumax/plus/blob/master/examples/colab.ipynb),
- installing pre-built wheels from the [GitHub releases](https://github.com/mumax/plus/releases/latest),
- building from source.

## Documentation

Documentation for mumax⁺ can be found at http://mumax.github.io/plus.
It follows the [NumPy style guide](https://numpydoc.readthedocs.io/en/latest/format.html) and is generated using [Sphinx](https://www.sphinx-doc.org). You can build it yourself by running the following command in the `docs/` directory:

```bash
make html
```

The documentation can then be found at `docs/_build/html/index.html`. However, to generate the class diagrams you should be on a Linux device and first install [clang-uml](https://github.com/bkryza/clang-uml/tree/master) otherwise they will not be generated.

## Examples

Lots of example codes are located in the `examples/` directory. They are either simple Python scripts, which can be executed inside said directory like any Python script

```bash
python standardproblem4.py
```

or they are interactive notebooks (`.ipynb` files), which can be run using Jupyter.

## Testing

Several automated tests are located inside the `test/` directory. Type `pytest` inside the terminal to run them. Some are marked as `slow`, such as `test_mumax3_standardproblem5.py`. You can deselect those by running `pytest -m "not slow"`. Tests inside the `test/mumax3/` directory require external installation of mumax³. They are marked by `mumax3` and can be deselected in the same way.

## Floating-point precision

mumax⁺ can use either single or double floating-point precision.
This can be controlled by the command-line argument `--mumaxplus-fp-precision` and/or the environment variable `MUMAXPLUS_FP_PRECISION`.

See this [tutorial page](https://mumax.github.io/plus/tutorial/precision.html) or [example notebook](examples/precision.ipynb) for more details.

## Contributing

Contributions are gratefully accepted. To contribute code, fork our repo on GitHub and send a pull request.
