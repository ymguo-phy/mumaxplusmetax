# MuMax+ MetaX development log

This independent port follows [mumax/plus at 20d8980](https://github.com/mumax/plus/commit/20d8980f3edfddfb1952f0f4bdfad92478d3ba0d).
Each build variant includes earlier changes. The default for direct builds is BASELINE.

## 2027-01-01 · V21 complete-step FFT selection and plane batches

- Preserved [V20](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.20-frozen) at `9746000`. Measured the V20 and V21 builds of `c611deb` and used the separate `12279ec` worker for the additional FP32 V19/V20/V21 comparison.
- Compared one, three and six batches of occupied planes for eligible 8-, 12- and 16-layer magnets. Retained the contiguous tensor layout and reused a compatible shared work area.
- Guarded the eight-layer FP32 field decision with a 2% margin. Timed real fixed steps for qualifying static models, restoring magnetization and time between trials. Required at least four wins in six rounds and more than 2% lower median time to replace the reference. Stored measured samples for later processes. See [build options and limitations](METAX.md).
- Retained [the first C550 run](test/metax/results/v0.21/pilot/) at `0efa3a4`, which showed a 2.42% FP32 eight-layer step regression. Fused the six static volume updates with torque evaluation in the second run.
- Added 56 tests covering cache validation, forced controls, changes to solver eligibility and callbacks. Added [independent batch controls](test/metax/results/v0.21/planes-summary.csv), [three-version cold starts](test/metax/results/v0.21/eight-summary.csv) and [cost estimates](test/metax/results/v0.21/workloads.csv) including the extra warmup time.

- On the C550 the revised 128×64×8 FP32 median step fell from 1281.49 to 927.03 microseconds (27.66% less time). Independent cold starts confirmed the steady-state gain against both V19 and V20, with an initial calibration cost of about 71 ms. Field-only execution did not improve. All ten 3D grid/precision pairs retained the full batch. See the [report](reports/v0.21/MuMaxPlus-MetaX-v0.21.pdf).

## 2027-01-01 · V20 film steps, layout timing and cache rechecks

- Kept [V19](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.19-frozen) at `b212ab4`. Tested both build variants from `2024a22`.
- Integrated the six fixed Dormand–Prince stage updates with the single-precision film torque kernel. Checked eligibility on every step and preserved method and tableau on failed adaptive setup.
- Balanced the order of eight-layer probes, repeated close decisions, and added age-based rechecks for persisted operator choices. A changed route is observable through `fft_split_info()`.
- On one C550 the two-version FP32 film step dropped from 1284.0 to 812.8 microseconds. Eight-layer FP32 step and field times rose 0.58% and 4.58%, while the FP64 step fell 0.30%. The 12 aged records were remeasured and replayed, including two deliberately misdirected choices restored to fused.
- Added [same-session film comparisons](test/metax/results/v0.20/film-baseline.csv), [independent cold starts](test/metax/results/v0.20/cold-summary.csv), [stale-record experiments](test/metax/results/v0.20/fft-recheck.csv) and the [V20 report and roadmap](reports/v0.20/).

## 2027-01-01 · V19 persistent route decisions, FP32 workspaces and eight-layer FFTs

- Added validated cross-process route records, single-precision plan and workspace sharing, probe buffer reuse and a second eight-layer fused kernel. Preserved [V18 at 592465d](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.18-frozen).
- Both C550 precisions passed 439 tests each. All 60 warm requests hit disk. Median model construction through first field took 15.52–41.12% less time. With two FP32 models after one step each, synchronized device-memory deltas fell by 50, 112 and 64 MiB on the three volumes.
- On 128×64×8, median step time fell by 0.47% in FP32 and 1.74% in FP64. FP64 replayed the legacy layout and varied with run order. The FP32 film slowed by 2.47%. CUDA FP32 on 96×48×12 retained a poor initial choice and slowed by 43.40%.
- Published [paired runs](test/metax/results/v0.19/), [route records](test/metax/results/v0.19/fft-cache.csv), [eight-layer controls](test/metax/results/v0.19/fft8-summary.csv), [memory snapshots](test/metax/results/v0.19/profile/) and the [development report](reports/v0.19/MuMaxPlus-MetaX-v0.19.pdf).

## 2027-01-01 · V18 fused demagnetizing operators

- Fused 24- and 32-point forward transforms, the three-component tensor product and cropped inverse transforms. Eligible double-precision split plans can borrow the native FFT work area on the same stream.
- Both C550 precisions passed 408 checks each. On the four tested 12- and 16-layer volumes, step time fell by 9.67–26.40% in FP32 and 14.18–17.83% in FP64. On the eight-layer control it rose by 0.33% and 0.36% respectively. Search overhead can outweigh steady-state gains on short runs.
- Published [paired data](test/metax/results/v0.18/), [operator controls](test/metax/results/v0.18/operator-pairs.csv), [CUDA allocation traces](test/metax/results/v0.18/profile/) and the [development report](reports/v0.18/MuMaxPlus-MetaX-v0.18.pdf). The frozen V17 commit is `d44b536`.

## 2027-01-01 · V17 split FFTs for regular grids

- Preserved [V16 at c2d344b](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.16-frozen). [Tested commit 30a473a](https://github.com/ymguo-phy/mumaxplusmetax/commit/30a473aec75c28f7a19a6c53d812eecf64840246) batches only occupied planes and compares strided, tiled and native transforms. Eight-layer volumes can also fuse the two 16-point FFTs with the demagnetization tensor product.
- On one C550, each V17 precision passed 372 regression tests. With FP64, complete step times dropped by 17.37% on 128×64×8, 22.59% on 512×256×1 and 18.03% on 128×64×16. The pooled 96×48×12 FP64 median rose by 9.39%. The report includes each round, execution order and fixed-mode controls.
- The selector checks each candidate against the native convolution and requires a greater than 5% timing reduction. Selection is process-local. The first search and additional vendor plans consume memory. The [CUPTI trace](test/metax/results/v0.17/profile/) measures CUDA allocations on the RTX 5070 Ti only.
- See the [build guide](METAX.md), [paired runs](test/metax/results/v0.17/), [report](reports/v0.17/MuMaxPlus-MetaX-v0.17.pdf) and [editable LaTeX](reports/v0.17/MuMaxPlus-MetaX-v0.17.tex). Compile twice with XeLaTeX in `reports/v0.17/`.

## 2027-01-01 · V16 double-precision FFT planning, workspace reuse and 3D tuning

- Preserved [V15 at c51cb93](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.15-frozen). [Tested commit 5c8af05](https://github.com/ymguo-phy/mumaxplusmetax/commit/5c8af05be729a9544658ac506e0483aaccdf7190) shares compatible FP64 plan pairs and scratch buffers across live executors. Open 3D self fields can benchmark and cache padded FFT dimensions.
- On one C550, V16 passed 339 checks per precision. For FP64 grids 105×63×9 and 98×56×12, step time fell by 11.18% and 13.12% and field time by 13.59% and 15.53% over V15. The first search took an estimated 358 and 138 steps to amortize. The three fixed grids showed less than 0.30% change in FP64 step time. All 30 second models reused the existing FP64 plan pair. C550 buffer savings are calculated from plan sizes.
- The CUDA allocation trace showed 48.375 MiB and 40.922 MiB less live device memory requested for two simultaneous models on 128×64×8 and 96×48×12. [CUPTI measurements](test/metax/results/v0.16/profile/) are specific to the tested RTX 5070 Ti.
- See the [build guide](METAX.md), [paired data and checks](test/metax/results/v0.16/), [report](reports/v0.16/MuMaxPlus-MetaX-v0.16.pdf) and [editable LaTeX](reports/v0.16/MuMaxPlus-MetaX-v0.16.tex). Compile twice with XeLaTeX in `reports/v0.16/` using the included ElegantBook 4.3 assets.

## 2027-01-01 · V15 full 3D integration, fused film torque and FFT profiling

- Preserved [V14 at 70c2cd0](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.14-frozen). [Tested commit b7417d5](https://github.com/ymguo-phy/mumaxplusmetax/commit/b7417d52ba2f009aa66d4dced64a1085775ea9a4) adds 3D vector snapshots, Runge–Kutta kernels for one to five terms, uniform exchange fused with FFT cropping and torque, and opt-in timing of five convolution stages.
- C550 full 3D steps took 17.55% and 20.21% less time in FP32, and 12.67% and 12.69% less in FP64. V15 won every paired round for both 128×64×8 and 96×48×12. Event recording adds overhead. The FP64 forward and inverse transforms accounted for 63.3% and 64.8% of the measured convolution intervals.
- FP64 film step times on C550 fell by 2.74% and 3.36% overall. The result varied with run order and the separate 513×257 demagnetizing field took 2.40% longer. [Timings, order checks and numerical comparisons](test/metax/results/v0.15/) include regressions.
- V15 passed 310 tests per precision on each of the C550 and RTX 5070 Ti. Use [fresh build directories](METAX.md). The [development report](reports/v0.15/MuMaxPlus-MetaX-v0.15.pdf) and [LaTeX source](reports/v0.15/MuMaxPlus-MetaX-v0.15.tex) use the original ElegantBook 4.3 class. Compile twice with XeLaTeX from `reports/v0.15/`.

## 2027-01-01 · V14 persistent FFT tuning and 3D demagnetization

- Preserved [V13 at 4e22e67](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.13-frozen). [Tested commit 37ee1fb](https://github.com/ymguo-phy/mumaxplusmetax/commit/37ee1fb39dbc87b25b982bc2506459df71c88b73) adds a versioned disk cache, precision-dependent FFT search budgets, and new 3D padding, paired tensor reads and cropping.
- The 513×257 film on the tested C550 skipped FP32 search, cutting median first use from 145.22 to 69.48 ms. FP64 searched once, then hit the disk cache in five new processes. The independent FP64 cold and warm medians were 206.55 and 73.82 ms. Regular-film FP64 steps took 1.66% longer.
- C550 3D field evaluations sped up by 1.514× and 1.508× in FP32 and 1.281× and 1.235× in FP64. All four comparisons won six of six rounds. Full 3D integration steps and CUPTI traces were measured on the RTX 5070 Ti only.
- V14 passed 233 tests per precision on each device. [Reproduction guide](METAX.md), [data and offline checks](test/metax/results/v0.14/), [report](reports/v0.14/MuMaxPlus-MetaX-v0.14.pdf) and [editable LaTeX](reports/v0.14/MuMaxPlus-MetaX-v0.14.tex) include the limitations. Run XeLaTeX twice in `reports/v0.14/` with the supplied original ElegantBook 4.3 class and assets.

## 2027-01-01 · V13 film FFT tuning and fused LLG torque

- Preserved [V12 at 5caa794](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.12-frozen). [Tested commit 853650b](https://github.com/ymguo-phy/mumaxplusmetax/commit/853650b9b9b8a4195b1ca5ba40310e3e9b3f1652) adds on-device FFT selection and a fused crop, accumulation and torque kernel. The release also accepts V12 and V13 in the Python build entry point.
- On C550, the 513×257 FP64 film selected 1152×540 in all six rounds. Its field and step ran 1.580× and 1.465× faster. The estimated crossover was 66 steps. FP32 kept 1050×540 and gained 1.050× per step with both features enabled. For that FP32 case, use `MUMAXPLUS_FFT_TUNE=off` to skip the 75 ms search. The regular FP32 film's separate field setup was 1.65% slower.
- V13 passed 211 tests per precision on C550 and RTX 5070 Ti. [Raw timings and checks](test/metax/results/v0.13/), [build instructions](METAX.md), [report](reports/v0.13/MuMaxPlus-MetaX-v0.13.pdf) and [editable LaTeX](reports/v0.13/MuMaxPlus-MetaX-v0.13.tex) include the two switches, negative results and numerical limits. Run XeLaTeX twice in `reports/v0.13/` using the supplied original ElegantBook 4.3 class and assets.

## 2026-12-31 · V12 spectral tensor and batched FFT setup

- Preserved [V11 at dde0a18](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.11-frozen). At `ffb046a`, center zero lag at the first FFT slot for eligible self fields, reuse the three-plane plan for two setup batches and pre-scale the real tensor. This halves tensor spectrum storage in both precisions. Retain complex spectra for displaced grids, periodic images and nondefault parameters.
- Reflect the far-field polynomial on eligible open grids. Preserve near-field Newell summation. Fixed the separate periodic-boundary comparison to repeat one discrete mask, with the original tolerance and an explicit zero-field check outside the geometry.
- C550 and RTX 5070 Ti each passed [171 V11 and 186 V12 tests per precision](test/metax/results/v0.12/checks.csv) plus isolated long-line checks. In six paired C550 rounds, setup through first evaluation on a 512×256 film was 1.704× faster in FP32 and 1.630× faster in FP64. The FP64 volume field was 1.041× faster. The FP64 odd-film step was 0.996× and the FP64 bias-only step was 0.951×.
- [Measured timings](test/metax/results/v0.12/), [Chinese report](reports/v0.12/MuMaxPlus-MetaX-v0.12.pdf) and [editable source](reports/v0.12/MuMaxPlus-MetaX-v0.12.tex). Run XeLaTeX twice in `reports/v0.12/` with the supplied original ElegantBook 4.3 class and assets.

## 2026-12-31 · V11 mcFFT compatibility and demagnetizing fields

- Preserved [V10 at 6a2c270](https://github.com/ymguo-phy/mumaxplusmetax/tree/metax-v0.10-frozen). At `211f3ef`, V11 defers FFT plans, uses a 1D plan for single rows and defaults to smooth film padding on MetaX. It also fixes far-field integer overflow and refreshes standalone stray fields after periodic boundary changes.
- Fused cropping and accumulation for the ferromagnetic effective field. In the [C550 paired runs](test/metax/results/v0.11/timings.csv), full steps on the two films with demagnetization ran 1.53–1.60× faster in FP32 and 1.21–1.32× faster in FP64. The film without demagnetization was essentially unchanged.
- V11 passed 171 tests per precision and a separate [524,288-point convolution](test/metax/results/v0.11/long-line.csv) on both C550 and RTX 5070 Ti. On C550, V10 was used for build, import and paired timing only. See [reproduction instructions](METAX.md).
- [Chinese development report](reports/v0.11/MuMaxPlus-MetaX-v0.11.pdf) and [editable LaTeX source](reports/v0.11/MuMaxPlus-MetaX-v0.11.tex). Run XeLaTeX twice in `reports/v0.11/` with the included ElegantBook 4.3 class and assets.

## 2026-12-31 · V10 uniform film exchange and bias

- At `6546399`, use a four-neighbor stencil only for a single nonperiodic ferromagnetic layer without geometry masks, DMI or material variations. Fuse uniform world bias when no anisotropy, local bias or stray field intervenes. Preserve separate exchange and energy observables.
- In V10, clear the last evaluated device field when removing dynamic terms. Added 23 tests covering exchange, parameter transitions, removal of scalar and vector time terms, and rejected steps. Fixed the multi-magnet stray-field fixture seed for paired input comparisons, retaining the original tolerance.
- CUDA 12.8 on RTX 5070 Ti passed 146 tests per precision for V10. V09 passed 140 with six V10-only skips. The [synchronized timings](test/metax/results/v0.10/timings.csv) use six alternating rounds of eleven samples. [CUPTI counts](test/metax/results/v0.10/launches-fp32.csv) were collected separately. MXMACA 3.11 passed both precision builds and imports. MetaX timings are pending.
- [Development report in Chinese](reports/v0.10/MuMaxPlus-MetaX-v0.10.pdf) and [editable source](reports/v0.10/MuMaxPlus-MetaX-v0.10.tex). Compile twice with XeLaTeX in `reports/v0.10/` using the supplied original ElegantBook 4.3 class and assets.

## 2026-12-31 · Validation at 6a4e222

- [CUDA timings and errors](test/metax/results/cuda-6a4e222.csv) compare V05 and V09 on a GeForce RTX 5070 Ti under CUDA 12.8. Use two alternating rounds and seven samples per round. Timings cover a single synchronized step. `smooth` changes only the candidate. No measured MetaX speedup is claimed.
- [CUPTI launch counts](test/metax/results/cuda-launches-6a4e222.csv) count one fixed Dormand–Prince step after warm-up, outside the timer. Each `k_pad` corresponds to one demagnetization convolution in these examples.
- CUDA single precision passed 85 tests for V06, 104 for V07 and 111 for V08 on their individual branches. The V09 candidate passed 123 tests in each precision. V05 passed 104 in each precision with 19 V07-specific tests skipped. MXMACA 3.11 compiled, linked and imported V05 and V09 in both precisions. Device execution on MetaX remains pending.

## Verification and sampling · 2026-12-31

- Add `test/metax/verify.sh` and `compare_device.py` for independent V05 and candidate processes. Record the active device, magnetization error, energy error, accepted step time and timing samples.
- Collect the three mean magnetization components together in Standard Problem 4. Keep the individual energy callbacks.

## V09 · 2026-12-31 · Reduce maxima with native wave shuffles

- Exchange maxima within each 64-lane MACA wave or 32-lane CUDA warp, then combine partials after one block barrier. Retain the summation order for averages and dot products.
- Exercise tail lanes, masks, multi-block reductions and rejection in `test/metax/test_reduce09.py`. V08 retains the shared-memory tree.

## V08 · 2026-12-31 · Share host demagnetization within each Runge-Kutta stage

- Reuse only the same host source in the same stage. Discard the field at every stage boundary, including retries. Dynamic parameter evaluations and nested solves invalidate reuse.
- Compare cached and uncached trajectories, multiple hosts, rejection and time terms in `test/metax/test_demag08.py`.

## V07 · 2026-12-31 · Use rank-two thin-film FFT plans and bounded optional padding

- Select rank two for a singleton convolution depth. Keep the full tensor for separated sheets. Set MUMAXPLUS_FFT_RANK=3 to compare with rank three.
- Default to compact padding. MUMAXPLUS_FFT_PADDING=smooth searches for even 2/3/5/7-smooth extents, with at most 1/12 extra per axis. Physical cells stay fixed.
- Check both policies against direct summation for masks, offsets, periodic images and volumes in `test/metax/test_fft07.py`.

## V06 · 2026-12-31 · External fields

- Add the uniform world field directly to the effective field at the original summation point. Skip the temporary vector field and its three component fills.
- Retain the external field evaluator for local bias, time terms and other magnets. Initialize its three components in one launch.
- Check a masked nonuniform film, field changes, time terms and a second magnet in `test/metax/test_bias06.py`. Use V05 as the reference.

## Earlier versions

- V05 · Fuse Runge–Kutta stage updates, normalization and embedded error partials.
- V04 · Batch the three Fourier transforms, reuse plans and avoid an unused fixed-step derivative.
- V03 · Optimize stream ordering and reductions.
- BASELINE · MXMACA port with the original CUDA path.
