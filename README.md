# cgfd3d-dynamic-cuda

`cgfd3d-dynamic-cuda` is a GPU finite-difference solver for 3D dynamic
earthquake rupture on planar faults embedded in elastic isotropic media.  It
uses an FP32 first-order velocity-stress formulation advanced by a four-stage
DRP/MacCormack Runge-Kutta scheme, a slip-weakening fault interface with
initial stress and friction fields, six configurable CFSPML/ABLEXP/free
boundaries, and CUDA-aware MPI decomposition in the fault-parallel and
vertical directions.

Detailed configuration, medium/source formats, numerical notes, and the
post-processing API are in the user manual
[`docs/user_manual/manual_CGFD3D.pdf`](docs/user_manual/manual_CGFD3D.pdf).

## Repository layout

| Path | Description |
|---|---|
| `cgfd3d/` | Python package: configuration, CLI, preprocessing, time stepping |
| `src_cuda/` | CUDA/C++ extension with the GPU operators |
| `preprocess/` | Example inputs and input generators |
| `post/` | Plotting helpers |
| `docs/` | User manual and usage details |
| `setup.py`, `pyproject.toml` | Build configuration |

## Quick start

Requirements: Python >= 3.8 with `torch`, `netCDF4`, `numpy`, `mpi4py`;
`pybind11` to build; `matplotlib` and `Pillow` for post-processing; CUDA
toolkit (tested with CUDA 11.8), a supported GPU architecture (default
`SMCODE=sm_86`), and a CUDA-aware OpenMPI installation.

### MPI requirements

Halo data is exchanged directly between GPU memories, so the MPI library must
be **CUDA-aware** (built with CUDA support).  A plain MPI build fails at the
first halo exchange with a CUDA-pointer error.  CUDA-aware options include:

- OpenMPI built with `--with-cuda` (e.g. a 4.1.x cuda-aware build);
- MPICH built with `--with-cuda`;
- MVAPICH2-GDR (GPU-Direct RDMA over InfiniBand);
- HPE hpcx (OpenMPI + UCX), NVIDIA HPC SDK MPI, Intel MPI 2021 or later.

Check an OpenMPI installation with:

```bash
ompi_info --parsable --all | grep mpi_built_with_cuda_support:value
# expected output: mpi_built_with_cuda_support:value:true
```

Build the extension from the repository root:

```bash
python3 setup.py build_ext --inplace
```

Generate the station and fault/grid inputs, run the 10 s rupture simulation,
and plot the final free-surface snapshot:

```bash
python3 preprocess/prep_station/gen_station.py
python3 preprocess/prep_fault/gen_fault_plane.py
python3 -m cgfd3d preprocess/config.json --verbose 101
python3 post/plot_example.py
python3 post/plot_rupture.py preprocess/config.json
```

The generated fault geometry/stress files (`preprocess/fault_plane/`), station
JSON files, and `output/` are ignored by git.  `post/plot_example.py` writes
`post/example_figure.png`.  `post/plot_rupture.py` writes final slip,
rupture time, peak slip rate, slip-rate GIF, fault-station traces,
moment-rate curve and PGV map to `output/figures/`.

## Default example case

A second, non-planar Tangshan fault example is provided in
`preprocess/config_tangshan.json`; see [`preprocess/README.md`](preprocess/README.md)
for its input and source-NetCDF generation commands.

| Item | Value |
|---|---|
| Wavefield grid | Fault-plane grid `100 x 460 x 230`, spacing 100 m; x normal `100` points, fault at `i = 50` (30-layer PML each side leaves about 2 km effective width on each side of the fault); y/z cover the fault plane plus PML margins |
| Fault plane | Vertical planar fault at `x = 0`; 400 points along strike y (40 km) x 200 points along depth z (20 km), spacing 100 m |
| Boundaries | Free top surface; 30-layer CFSPML on x sides, y ends, and bottom |
| Medium | Homogeneous elastic half-space: `rho = 2670 kg/m^3`, `vp = 6000 m/s`, `vs = 3464 m/s` |
| Initial stress | `Sv = 120 MPa`, `SH = 1.88 Sv`, `Sh = 0.38 Sv`, vertical axis order `diag(SH, Sh, Sv)` (`stress_axis_order = "physical"`), fault strike `120 deg` (SH azimuth `100 deg`), shallow scaling floor `0.05` |
| Friction | Slip region `j = 50..350`, `k = 50..200` (1-based fault-plane indices): `mu_s = 0.94` (max `Ts/(mu_s|Tn|) = 0.923`), `mu_d = 0.24`, `Dc = 0.2 m`; locked outside (`mu_s = 1500`) |
| Nucleation | Circular patch radius 1 km at fault-plane `(j, k) = (200, 150)`, outer 15-layer cosine transition |
| Stations | 7 surface stations `recv0_x_y_z..recv6_x_y_z` across the fault at `y = 20000 m`, `z = 0`; 6 fault stations `recv1_y_z..recv6_y_z` on the fault plane |
| Time and output | `dt = 0.004 s` (CFL-safe, below the estimated 12.5 ms limit), 2500 steps (10 s); free-surface velocity snapshot every 100 steps (25 frames); fault output every `io_skip = 100` steps (`fault_i1_*.nc`; frame `m+1` time `t0 + (1 + m*100)*dt`, times read from the file `time` variable) |

## MPI runs

MPI decomposition is restricted to `y` and `z`: `x` is the fault-normal
direction and has few grid points.  An explicit
`"parallel": {"process_grid": [npx, npy, npz]}` must have `npx = 1` and
`npy * npz` equal to the MPI process count; any `npx != 1` stops with an
error explaining this restriction.  For example, with 4 GPU ranks use
`"process_grid": [1, 2, 2]` (or `[1, 4, 1]`, `[1, 1, 4]`):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 mpirun -np 4 python3 -m cgfd3d config.json
```

`"parallel": {"process_grid": "auto"}` (or omitting `parallel` under
`mpirun`) enumerates every feasible `[1, npy, npz]` split with
`npy * npz = P`, runs each candidate for `auto_tune_steps` time steps
(default 20), and selects the fastest; candidate timings, the selected grid,
and per-rank blocks are written to `<output.directory>/process_grid.txt`.
Serial runs never initialize MPI, and multi-process fault output is bitwise
identical to the serial run.

### Multi-node runs

Hostfile lines use `node slots=8`; use a CUDA-aware MPI build and shared
filesystem; do not set `CUDA_VISIBLE_DEVICES`.  Set `parallel.process_grid`
for the total process count (`[1, 3, 8]` or `"auto"` for 24 processes):

```bash
mpirun --hostfile hosts hostname
mpirun --hostfile hosts -np 24 python3 -m cgfd3d preprocess/config.json
mpirun --hostfile hosts --map-by node:8 -np 24 python3 -m cgfd3d preprocess/config.json
mpirun --hostfile hosts --map-by ppr:N:node -x CUDA_VISIBLE_DEVICES=0,1,2,3 -np 24 python3 -m cgfd3d preprocess/config.json
```

Details: [`docs/user_manual/manual_CGFD3D.pdf`](docs/user_manual/manual_CGFD3D.pdf),
"Running Simulations" -> "Multi-node runs".

## Algorithm references

The numerical algorithms implemented in this code are based on the following publications:

1. W. Zhang and X. Chen, "Traction image method for irregular free surface boundaries in finite difference seismic wave simulation," *Geophysical Journal International*, 167, 337-353, 2006 (traction-image free-surface treatment).
2. W. Zhang and Y. Shen, "Unsplit complex frequency-shifted PML implementation using auxiliary differential equations for seismic wave modeling," *Geophysics*, 75(4), T141-T154, 2010 (unsplit CFS-PML).
3. W. Zhang, Z. Zhang, and X. Chen, "Three-dimensional elastic wave numerical modelling in the presence of surface topography by a collocated-grid finite-difference method on curvilinear grids," *Geophysical Journal International*, 190(1), 358-378, 2012 (3-D collocated-grid curvilinear finite-difference formulation).
4. H. Li, "Structured Grid Generation under Complex Topography Conditions and Heterogeneous Computing for Seismic Wave Simulation," PhD thesis, Southern University of Science and Technology, Shenzhen, China, 2025 (structured grid generation and heterogeneous-computing implementation).

## Documentation

See the [user manual](docs/user_manual/manual_CGFD3D.pdf) for configuration, formats, numerical methods, and post-processing.

## License

MIT License. See [LICENSE](LICENSE).
