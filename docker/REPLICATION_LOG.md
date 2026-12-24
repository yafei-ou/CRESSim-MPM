---
venue: IROS
year: 2025
repo: yafei-ou__CRESSim-MPM
url: https://github.com/yafei-ou/CRESSim-MPM
commit: 09aa500
paper: "CRESSim–MPM: A Material Point Method Library for Surgical Soft Body Simulation with Cutting and Suturing"
languages: C++, CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/fig3_bench.cpp, docker/evaluate_fig3.py, docker/checks.cpp, docker/run_demo.sh, docker/run_upstream.sh, docker/patches/
base_image: "nvidia/cuda:12.4.1-base-ubuntu22.04 (build), ubuntu:22.04 (run)"
gpu_required: "yes"
data: none (the scenes are built in code, as in the paper)
demo: "Fig. 3 of the paper (time per step against particles, 4 solver settings, v1.0.1 and v2.2.0), then headless checks of conservation, contact, coupling, cutting, needle and thread, and stiffness"
run_command: "docker build -t cressim:demo . && docker run --rm --gpus all cressim:demo"
result: partial
result_detail: "Fig. 3 repeated on an RTX 3090 with the paper version and the current one, 2 runs: linear growth, same order, ratios at 1e6 particles PB20/PB10 1.89-2.05 (paper 1.96), PB10/MLS 0.96-1.00 (1.00), Standard/MLS 1.34-1.41 (1.50); own checks 17 of 24 paper behaviours and 2 of 14 physics checks within the limits set before, so the first demo ended with FAIL; stiffness depends on the grid cell size; the Unity cutting and suturing scenes and the dVRK were not tested"
fixes: "no upstream file changed; CUDA 12.4 from NVIDIA's public apt; only architecture 8.6 compiled; windows of the examples on Xvfb, closed with Escape; comparison build with four small patches (MLS, standard, co-rotational law, mesh field)"
image_size: 398 MB
build_minutes: 2
work_minutes: 40
date: "2026-12-24"
---

# CRESSim-MPM

## Summary

CRESSim-MPM is a CUDA library for soft bodies with the material point method (MPM), with three solvers (standard, MLS-MPM,
PB-MPM) and special geometries for scalpel, needle and thread. The only figure of the paper with numbers, Fig. 3
(time per step against particles), was repeated with the authors' own benchmark scene on an RTX 3090: same linear growth,
same order and nearly the same ratios, with the release closest to the paper (v1.0.1) and with the current one (v2.2.0).

The other checks are ours. Free fall, mass, linear momentum, contact force, two-way coupling and CPU/GPU agreement are good.
Cutting plane, blade edge and thread work when they do not lie exactly on a layer of grid nodes. The elastic stiffness,
rotation and the co-rotational material do not follow the equations of the paper; causes and trial patches are below.

The result is **partial**: our first demo ended with `FAIL` against the limits written before the first run, and the
cutting and suturing scenes of the paper (Unity) could not be run.

## Repository

- HEAD `09aa500` = tag v2.2.0 (24 Dec 2025), equal to upstream on 24 Dec 2026. The history has 10 releases.
- Paper version: arXiv v3 is of 2 Jul 2025; v1.0.1 (`59a5426`) is of 3 Jul 2025. The paper does not name a release; v1.0.1 is the nearest.
- `tests/test_benchmark/main.cu` is the scene of Fig. 3: 56^3 = 175,616 nodes and seven cubes with exactly the particle numbers of the figure.
- One issue (#1, open) asks for the Unity plugin of the paper. The author attached a preliminary package there; it holds scripts and binaries, no scenes.

## Steps

1. Read the paper (arXiv 2502.18437 v3). The values of Fig. 3 were read from the vector drawing in the PDF and checked against the page image.
2. **Pass criterion, written before the first run**:
   - Fig. 3, for v1.0.1 and v2.2.0: R^2 >= 0.98 for each curve; order PB20 > Standard > PB10 and MLS at 1e6 particles; the three ratios within 30 % of the paper. Absolute times are not judged (other card).
   - Group "paper": SVD error < 1e-2; free fall 1 %; mass 1e-6, momentum 1e-3; contact force = weight 5 %, speed < 0.02 m/s; coupling momentum 2 %; CPU = GPU 1e-3 m; slicer, spine/edge, arc and line limits as printed by the demo.
   - Group "physics", reported apart and not part of PASS: velocity gradient 1 %, column stiffness 20 %, material law 1 %, mesh field RMS 0.01, angular momentum 95 %, reset to rest. Most failures here were expected from reading the code, and this was written down before the run.
3. Built with CUDA 12.4 (paper: 12.4.1), `-j2`, containers with `--cpus=2`. Built without errors at the first try.
4. First run of the checks: 17 of 24 and 2 of 14. The limits were **not** changed. Added afterwards, as `INFO` lines that do not count: the cutting and thread checks in a general position, and the rest speed from displacements.
5. Wrote a patch to test the causes (now four files in `docker/patches`). It is compiled into a second program (`checks_fixed`) and never used for the result. A first version also corrected PB-MPM, which then became unstable with every relaxation tried (25, 50, 75, 100), so PB-MPM is left as upstream.
6. The authors' 14 tests and examples ran on a virtual display and ended with exit code 0 and no logged error (this shows that they run, not that they are right). First try: the C API library was missing in the image and Escape was sent too briefly; both were faults of our scripts.
7. Full demo twice; the verdicts of all checks were the same.

## Result

### Fig. 3 (ms per 0.02 s step; median of 3; two full runs)

| At 1e6 particles | Paper, RTX 4090 | v1.0.1, RTX 3090 | v2.2.0, RTX 3090 |
| --- | --- | --- | --- |
| MLS-MPM | 28.5 | 27.8 / 29.4 | 27.9 / 28.9 |
| PB-MPM, 10 iterations | 28.5 | 27.3 / 29.3 | 27.6 / 27.7 |
| PB-MPM, 20 iterations | 55.9 | 52.7 / 55.2 | 55.0 / 56.9 |
| Standard MPM | 42.7 | 39.1 / 39.4 | 38.3 / 39.3 |
| PB20 / PB10 | 1.96 | 1.93 / 1.89 | 1.99 / 2.05 |
| PB10 / MLS | 1.00 | 0.98 / 1.00 | 0.99 / 0.96 |
| Standard / MLS | 1.50 | 1.41 / 1.34 | 1.37 / 1.36 |

R^2 is at least 0.998 for all curves. In the first run, from 456,533 particles up, our times are 0.90 to 1.14 of the paper's; for 1,000 particles they are 1.3 to 1.5 times longer.
That a 3090 equals a 4090 here is unexpected; is the time limited by memory or atomic operations? Not checked.
The computer was shared with other work.

### Checks of v2.2.0 (two full runs)

| Check | Result | Limit |
| --- | --- | --- |
| Free fall 0.6 s, 3 solvers | 1.7717, 1.7069 (PB, step 0.02 s), 1.7717 m; theory 1.7658 | PASS |
| Mass and linear momentum, 3 solvers | mass exact; momentum 8e-5 or better | PASS |
| Force on a plane at rest, 3 solvers | 9810 N, weight 9810 N | PASS, but PB fails the speed limit (see below) |
| Two-way coupling, ball of 500 / 2000 / 8000 kg, 3 solvers | total momentum within 5e-4; heavier ball slows less | PASS |
| CPU against GPU, 3 solvers | RMS below 2e-6 m | PASS |
| Needle arc: sideways / tangent motion | 0.238 / 0.0002 m (MLS), 0.245 / 0.0002 m (PB) | PASS |
| Thread line: sideways / tangent | 0.240 / 0.076 m (MLS), 0.249 / 0.028 m (PB) | MLS FAIL, PB PASS |
| Halves sliding along the slicer (1 at start) | -0.01 (MLS), -0.01 (PB) | FAIL (> 0.8) |
| Blade: spine / edge pushes the block | 0.58 / 0.37 m/s (MLS), 0.60 / 0.44 m/s (PB) | FAIL (> 2 x) |
| SVD: U S V^T against the matrix | error 1.69 (singular values right, 6e-5) | FAIL |
| Same cutting checks 0.07 m off the grid nodes (INFO) | halves 1.000; spine / edge 0.59 / 0.016 and 0.49 / 0.018 m/s; line tangent 0.0000 m | within the limits |

The PB-MPM rest speed (0.196 m/s = g x 0.02 s) comes from our reading: PB-MPM adds gravity to the stored velocity after moving the
particles. From displacements the speed is 0.0000 m/s. The check stays counted as FAIL.

### Findings in the code (same lines in v1.0.0, v1.0.1 and v2.2.0)

| Finding | Evidence | With the trial patch |
| --- | --- | --- |
| **Stiffness depends on the cell size.** MLS: C = 4/dx x B (`mls_mpm_algorithm.h:371`) although the distances are in metres, so 4/dx^2 is needed. Standard: the shape function gradients miss 1/dx in the force and in the velocity gradient (`standard_mpm_algorithm.h`). | Column under its weight, cell 0.2: sag 3.8 x (MLS) and 16.8 x (standard) the elastic theory; the same column with cell 1: 0.81 and 0.79. Velocity gradient exactly 0.200 x the true one. | 0.80 and 0.78 at cell 0.2; 0.79 and 0.78 at cell 1; gradient exact |
| **MLS and PB velocity gradient is transposed.** `outerProduct` (`mat33.h:292`) fills by rows a constructor that takes columns, so `v.outerProduct(d)` is d v^T. The standard solver calls it the other way round and is right. | Unit test: result = 1.000 x A^T. A freely turning block loses all its rotation in 0.5 s (MLS -0.1 % left). | MLS keeps 100.4 %; PB-MPM not changed |
| **`eCoRotational` runs the linear elastic law**: `break` missing in `computeStress` (`constitutive_models.h:110`). The `break` alone is not enough, see below. | Stretch 1.3: 6.25e5 Pa, equal to the linear elastic law; co-rotational law 4.18e5 Pa | 4.18e5 Pa |
| **`svd3` decomposes the transposed matrix**: the comment says A = U S Vt, the result is A^T. Hidden for the co-rotational law by the missing `break`; PB-MPM uses it. | SVD check above | not changed (the patch transposes U Vt in the co-rotational law) |
| **Mesh distance field: x and z weights swapped** in the trilinear interpolation (`sdf.h`, three places). | `sphere.obj`: RMS error 0.035 for cell 0.1 | 0.007 |
| **`ParticleObject::reset()` keeps the velocity.** | -4.90 m/s before, -5.10 m/s one step after | not changed |
| **Cutting plane on a node layer does not cut**: the side of a node is found from particle position plus distance, so rounding may put the same node on both sides. `example_cutting` has its blade on such a layer (x = 0, grid from -5 in steps of 0.2). | Halves stick on the layer, are free 0.07 m beside it | same |

Conventions checked before calling these faults: with cell size 1 (all lengths in cells) the scale of both solvers is right, but the README,
examples, tests, and the default of the authors' Unity package use 0.2. The matrix is documented as column-major and `M * v` agrees
with that, so the transposed gradient is not a storage choice. The contact "force" is an impulse, as the paper says; our coupling uses it as the Unity package does.

The remaining 20 % in the column comes mostly from the walls: in a column four times wider the ratio is 0.92 to 0.95 (see the next section).
PB-MPM has no physical stiffness, so its scale is a matter of tuning; its transposed gradient seems to be needed for stability with the present constraint step. Why is not known.

Output of the first demo (second run):

```
[fig3] v1.0.1  PASS order at 1e6 particles: PB20 > STD > PB10 and MLS
[fig3] current PASS PB20/PB10 at 1e6 particles: 2.05, paper 1.96 (limit +-30%)
SUMMARY,paper 17/24,physics 2/14
[demo] RESULT: FAIL (Fig. 3: PASS; paper behaviours: FAIL)
```

### Each patch alone (added on 24 Dec 2026, not judged)

Every patch was built and tested alone against v2.2.0. These checks are the lines `INFO` of the demo.

**Is there a rule for the units?** We found none in the README, the examples, the C API or the authors' Unity package (its default cell is also 0.2). One rule could not explain
both solvers: with the same constants, the MLS solver behaves like E x dx and the standard solver like E x dx^2. The paper (Eq. 2 and 5, and M = dx^2/4) uses physical gradients, and its Eq. 11 has B = sum N v (x_I - x)^T, the orientation of `mls_gradient.patch`.

A 2 m column with E = 5e5 Pa and nu = 0.4, always the same metres. How far the top sinks (theory 18.3 mm):

| Cell | MLS, released | MLS, `mls_gradient.patch` | Standard, released | Standard, `standard_gradient.patch` |
| --- | --- | --- | --- | --- |
| 0.4 | 32.7 mm | 13.6 mm | 87.9 mm | 14.3 mm |
| 0.2 | 66.7 mm | 14.1 mm | 294 mm | 14.3 mm |
| 0.1 | 126 mm | 14.5 mm | 723 mm | 14.3 mm |

In a column four times wider it sinks 17.0 mm with only the MLS patch, 17.4 mm with only the standard patch, and 16.8 and 17.1 mm with all patches.

- **Consequence for users**: constants tuned with a cell of 0.2 give a material about 5 times (MLS) or 25 times (standard) stiffer after the change, so the time step may have to be smaller.
  A block with the size and mass of the examples stays stable on a plane with MLS for E = 1e5, 5e5 and 1e6 Pa and steps of 2 ms. The standard solver is stable for 1e5 and 5e5 Pa, but **not for 1e6 Pa with 2 ms** (it blows up); with 1 ms it is.
- With the MLS patch a falling block needs longer to come to rest (4 s after the start its mean speed is 0.009 m/s instead of 0.0002 m/s), probably because the wrong gradient also damped the motion.
- **Orientation.** The transposed matrix does not cancel out: the same matrix is used in the next transfer to the grid as `affine * nodeParticleDistance`. Changing only the scale leaves 0 % of the angular momentum
  after 0.5 s, the orientation and the scale together 100.4 %. It is easy to miss, because the symmetric part (stretch and shear) is the same.
- **The `break` alone makes things worse.** `computeCoRotationalStress` uses `svd3`, which decomposes the transposed matrix, so a rotated particle gets a false stress: for a rigid turn of 10 degrees 1.8e5 Pa instead of 0.
  With only the `break`, blocks on a plane blow up with the MLS solver. With `(u * vt).transpose()` as well (`corotational.patch`), the stress is right for 0, 10 and 30 degrees, and the blocks are stable.
- **PB-MPM: we have no working correction.** Changing only the orientation of its gradient keeps 15 % of the angular momentum instead of 0 %, but a block on a plane becomes unstable after about 8 s.

## How to reproduce

```bash
git clone -b osrr-docker https://github.com/OpenSourceRoboticsRepos/yafei-ou__CRESSim-MPM.git
cd yafei-ou__CRESSim-MPM
docker build -t cressim:demo .
docker run --rm --gpus all cressim:demo                    # about 2 minutes on an RTX 3090
docker run --rm --gpus all -e MODE=fast cressim:demo       # checks only, seconds
docker run --rm --gpus all cressim:demo run_upstream.sh    # the authors' tests and examples
```

The demo prints every criterion with the limits above. Its exit code only tells if the working parts work; `-e STRICT=1` asks for all criteria, and `-e REPEATS=3` gives the three timing runs of the table.
GPUs older than RTX 30 need `--build-arg CUDA_ARCHS="75;86"` or similar. Keep files with `-e OUT_DIR=/out -v <dir>:/out` (`<dir>` writable for uid 1000).

## Limitations / notes

- Not tested: the Unity cutting and suturing scenes (Figs. 1, 12, 13; the editor needs an account and the scenes are not public), the dVRK teleoperation, and the experimental effective-mass contact beyond one run (it behaved like the default).
- Figs. 5 to 9 are pictures without numbers. Our checks test the behaviour they show, with our own scenes and limits.
- `clock()` in the upstream benchmark counts CPU time; we measured wall time.
- The paper prints C = B D in eq. (11); with D = dx^2/4 the usual form is C = B D^-1. The code has neither.
- Read but not tested: PB-MPM divides by the square root of det(F) in 3D, while eq. (15) prints det(F).
- CPU solvers exist and agree with the GPU ones; a run on a machine without a GPU (`createFactory` with `buildGpuData = false`) was not tried. Fig. 3 needs the GPU.
- `SceneImpl::advance()` adds the steps in single precision, so 0.02 s with steps of 0.5 ms makes 41 steps instead of 40 (contact impulse 1.025 x the weight). The steps of the examples (2 ms) are not affected.
- All runs used at most 2 CPU cores.

## Reviewer note (2026-12-24)

- The ratios and R^2 of Fig. 3 were computed again from the raw times of both full runs with a separate script: same values.
- The causes were read in the source of 09aa500. `mls_mpm_algorithm.h`: the node distances are in metres (`* cellSize`), and the affine matrix is scaled
  with `4 * invCellSize` instead of `4 * invCellSize^2`, the factor that the same file uses for the stress. `standard_mpm_algorithm.h`: the weight gradients
  are per cell and are never divided by the cell size. `outerProduct` fills a column-major matrix row by row, so MLS and PB get the transposed matrix, while the
  argument order in the standard solver compensates for it. `constitutive_models.h:110`: no `break`. `sdf.h`: values and weights use opposite x/z orders.
  `reset()` restores the positions only.
- The limits were written at 18:01, before the first complete run (18:04). The "physics" group was chosen after reading the code; it does not decide the result.
- `partial` is right: the only figure with numbers is reproduced in its trends; cutting and suturing in Unity and the robot were not tested.
