# MuMax+ MetaX development log

This independent port follows [mumax/plus at 20d8980](https://github.com/mumax/plus/commit/20d8980f3edfddfb1952f0f4bdfad92478d3ba0d).
Each build variant includes earlier changes. The default for direct builds is BASELINE.

## V06 · 2026-12-31 · External fields

- Add the uniform world field directly to the effective field at the original summation point. Skip the temporary vector field and its three component fills.
- Retain the external field evaluator for local bias, time terms and other magnets. Initialize its three components in one launch.
- Check a masked nonuniform film, field changes, time terms and a second magnet in `test/metax/test_bias06.py`. Use V05 as the reference.

## Earlier versions

- V05 · Fuse Runge–Kutta stage updates, normalization and embedded error partials.
- V04 · Batch the three Fourier transforms, reuse plans and avoid an unused fixed-step derivative.
- V03 · Optimize stream ordering and reductions.
- BASELINE · MXMACA port with the original CUDA path.
