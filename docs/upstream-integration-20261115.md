# Upstream integration — 2026-11-15

## Scope

Merge upstream `polyfem/polysolve@623a7ea` into `iteration-callback` at
`43ca2e6` (merge base `da4e7fe`). Four upstream commits:

- #122: `line_search/accept_energy_decrease_in_grad_mode`, default off.
- #124: hypre from `hypre-space/hypre`; the block size leaves the solver
  options (`block_size`, `block_dim`, `Hypre/dimension`) for
  `Solver::set_block_size`, which `linear::Solver::create` calls with a new
  `dimension` argument; `Problem::dimension()` and `Problem::block_mapping()`;
  `nonlinear::Solver::create` and the Newton and BFGS strategies pass the
  dimension on.
- #125: one shared team of nano-mpi rank threads (`mpi_utils/RankTeam`);
  hypre state per thread (`HYPRE_ENABLE_THREAD_LOCAL`); `HypreSolver` splits
  its rows across the ranks in MPI builds; `Hypre/use_gpu`.

The merge stops at the tip, not at `621e8fb` (the commit upstream PolyFEM
pins): at `621e8fb` the rank threads share hypre's global state, which #125
repairs.

## Conflicts

- `cmake/recipes/hypre.cmake`: upstream's `hypre-space/hypre@3fabfe4`
  replaces the fork's pinned snapshot of the `thread-mpi-backend` branch.
- `nonlinear/descent_strategies/BFGS.cpp`: the constructor keeps the fork's
  secant guard and gains upstream's `dimension` argument; the update keeps the
  fork's guarded form and gains upstream's `block_mapping` call before the
  factorization.

The rest of `src/polysolve/nonlinear` merged without conflict. Upstream's
changes there are the dimension pass-through, the block-mapping calls in
Newton, and the line-search option.

## Two breaks the merge did not flag

1. **Hand-built line-search parameters.** `LineSearch` now reads
   `accept_energy_decrease_in_grad_mode` unconditionally. The fork's tests
   that build complete line-search parameters by hand (`test_wolfe.cpp`,
   two places in `test_nonlinear_solver.cpp`) did not set it: 15 of 67 cases
   failed with a JSON type error. The tests now set the key. Parameters that
   go through `Solver::create` get the default from the spec and were never
   affected.
2. **`Hypre/dimension`.** With the option gone from the spec, a scene that
   sets it fails strict validation, and the Houdini asset sets it on every
   Hypre scene (`dimension: 3`, to switch BoomerAMG to its elasticity
   settings). PolyFEM, the fork's and upstream's, passes no dimension to
   `Solver::create`, so removing the key from the scenes would have left
   Hypre at block size 1. Commit `f91643e` accepts `Hypre/dimension` again: a
   positive value sets the block size and the default 0 leaves the value the
   caller supplied. `get_info` reports `block_size`. Test
   `hypre_dimension_option` covers both routes. This is a deliberate
   difference from upstream's spec.

`block_dim` (MAS, CPUHybrid, GPUHybrid) is not restored: nothing in the fork
or the asset writes it.

## Behaviour to know about

- **Hypre uses rank threads by default** in MPI builds (the fork's default on
  macOS and Linux): `NANOMPI_NUM_RANKS` sets the count, default one per core.
  PolyFEM's `--max_threads` does not limit it. Results depend on the count:
  on `bench_spmd 32 Hypre` the relative residual was `4.187e-11` at 1 rank,
  `8.472e-11` at 2, `4.571e-11` at 4 and `9.138e-11` at the default on an
  18-core machine; two runs at the default and two at 4 ranks repeated their
  value. A Hypre scene can therefore differ between machines with different
  core counts. Whether PolyFEM should set the rank count is an open question
  for the user (task PS-1 in PolyFEM's
  `docs/upstream-merge-plan-20261115.md`).
- Scenes that do not select Hypre, CPUHybrid, GPUHybrid, MAS or AMGCL run the
  same code as before apart from the unused dimension argument.

## Validation

Native macOS arm64, AppleClang (Command Line Tools), default MPI-enabled
configuration.

| Check | Result |
| --- | --- |
| PolySolve suite, Release | 68 cases / 3,049 assertions pass (67 / 3,046 before the `Hypre/dimension` test was added) |
| `bench_spmd 32`, CPUHybrid and Hypre at 1, 2, 4 ranks | all converge below `1e-8`; CPUHybrid residuals equal the 2026-09-26 record (`3.668e-11`, `2.281e-11`, `4.927e-11`) |
| MPI runtime linked into `bench_spmd` | none |
| PolyFEM `320a08c1b` built against the merge, RelWithDebInfo | builds without source changes |
| PolyFEM full `unit_tests` | 441 cases / 5,179,398 assertions pass, on the binary with `f91643e` (19 minutes); the same on the binary before it |
| Five semi-implicit smokes, `--max_threads 1`, against the shared binary (PolyFEM `ffa2bca90` plus the uncommitted content of `320a08c1b`, PolySolve `43ca2e6`) | all 25 VTUs byte-identical |
| Houdini asset tests, `POLYFEM_BIN` = the merged binary | 31 of 31 files pass, including the Hypre export-and-run case that failed before `f91643e` |

Not covered: Linux and Windows (the fork's CI runs on push to
`iteration-callback`), CUDA, the large-index configuration, timing of Hypre
on production scenes, and a comparison of Hypre results before and after the
merge on a PolyFEM scene.

## Evidence

`upstream-merge-work/logs/` in the parent workspace: `polysolve-build.log`,
`polysolve-unit-tests*.log` (the first holds the 15 failures),
`polysolve-bench.txt`, `polyfem-build.log`, `polyfem-unit-tests*.log`,
`hda/`. Smoke outputs: `upstream-merge-work/smoke-base/` and
`smoke-merged/`.
