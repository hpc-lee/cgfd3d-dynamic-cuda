# cgfd3d-dynamic-cuda Preprocessing

`preprocess/` contains two dynamic-rupture examples and their input
generators.  The generated binary inputs (fault geometry/stress NetCDF
files), source files, and solver outputs are ignored by git and must be
regenerated before a run.

## Tangshan fault example

`preprocess/config_tangshan.json` is the single configuration file for the
non-planar Tangshan fault case.  It contains both the solver sections
(`grid`, `metric`, `time`, `boundaries`, `medium`, `snapshots`, `fault`,
`output`, `parallel`, ...) and a `preprocess` section with the Tangshan
preparation inputs:

- `surface`: trace `prep_fault/data/tangshan_strike_reverse.txt` (ordered
  southwest to northeast, strike 40.7 deg) and dip profile
  `prep_fault/data/tangshan_dip.txt` (70 deg, 20 km; a four-segment option is
  also provided), Bessel-1841 UTM, strike fit tolerance and ellipsoid.
  Convention: trace point order is the strike direction (first point to last
  point), dip direction is strike + 90 deg (dipping to the right looking
  along strike; 130.7 deg southeast for Tangshan), and the dip side is the
  hanging wall; `preprocess.grid.dip_direction_sign` (+1 default, -1
  optional) can flip the dip side.
- `grid`: strike/dip spacing 90 m, 100-point padding along strike at both
  ends and 100 points in depth, interpolation method, and physical x
  extents relative to the fault plane (`x_left_distance_m = 8910`,
  `x_right_distance_m = 9000`).
- `friction`: slip-region bounds given as physical distances from the padded
  strike ends, from the bottom, and from the surface (9000 m from each padded
  strike end, 9000 m from the bottom, 0 m from the surface), plus `mu_s =
  0.55`, `mu_d = 0.275`, `Dc = 0.4 m`, locked `mu_s = 1000`.  On the curved
  Tangshan surface the resolved deep criticality varies along strike; with
  `mu_s = 0.5` the maximum outside the nucleation transition is 1.021 (26% of
  the points outside the transition above one, i.e. would fail at t = 0), so the generator
  requires at least 0.5375 and `mu_s = 0.55` is used (max 0.9284).
- `initial_stress`: `Sv = 120 MPa`, `SH = 1.5 Sv`, `Sh = 0.5 Sv`,
  `stress_axis_order = "physical"` (`diag(SH, Sh, Sv)`), `SH` azimuth 87 deg,
  shallow scaling floor 0.05.  On a planar 40.7 deg strike this gives a deep
  criticality of about 0.92; the curved trace makes the local normal rotate
  and the maximum in the slip region 0.9284 at `mu_s = 0.55`.  The local
  strike used for the stress rotation is taken from
  `surface.strike_estimate_deg` and written back to
  `initial_stress.strike_deg` by the generator.
- `nucleation`: circular patch radius 1.5 km at 54600 m along strike from the
  first trace point and 9000 m depth, with 15-layer cosine transition.
- `stations`: surface stations located on the trace at an along-strike
  position with signed normal offsets (1.2 km left, 2.1 km right), and fault
  stations located at 63600, 45600, 27600 and 9550 m along strike and
  9900 m depth.
- `output`: fault-geometry directory and generated station-file paths.

The medium parameters `rho = 2670`, `vp = 6000`, `vs = 3464` appear only once
in the top-level `medium` section and are shared by the fault preparation,
source preparation, and wavefield solver.

Workflow: edit only `preprocess/config_tangshan.json`, run the two
preparation scripts, then run the solver:

```bash
python3 preprocess/prep_station/gen_station_tangshan.py \
  --config preprocess/config_tangshan.json
python3 preprocess/prep_fault/gen_fault_tangshan.py \
  --config preprocess/config_tangshan.json
python3 -m cgfd3d preprocess/config_tangshan.json
```

`gen_station_tangshan.py` writes the surface-station JSON (default
`preprocess/station_tangshan.json`, from `preprocess.output`) and prints each
station's distance to the trace and its side.  `gen_fault_tangshan.py`
resamples the fault trace uniformly by arc length (forcing both endpoints to
the input trace endpoints), builds the piecewise-dipping surface, writes
`preprocess/fault_plane_tangshan/fault_coord_1.nc` (including `x/y/z`,
`vec_n/vec_m/vec_l`, and the fault-plane area factor `jac`),
`init_stress_1.nc`, and `preprocess/fault_station_tangshan.json`, and writes
the derived solver fields back into `preprocess/config_tangshan.json`:

- `grid.shape = [200, 1007, 310]`, `grid.fault_interval = 90.0`, and
  `grid.origin = {utm_x, utm_y, azimuth}` from the trace origin and strike;
- `fault.x_index = [99]` from the physical x extents;
- `fault.grid = [[100, 906, 100, 309]]` (0-based global box; 1-based active
  box `j = 101..907, k = 101..310`);
- `fault.geometry_directory`, `fault.initial_stress_directory`,
  `fault.station_file` and `stations.file` from `preprocess.output`.

Along-strike distances in the physical inputs are measured on the top trace
from the first trace point; depths are vertical distances below the free
surface; slip-region bottom/surface distances use the vertical dip spacing.
The generator resolves them to the nearest fault-geometry grid node and
prints the resolved global slip region and nucleation center (currently
`[706, 209]`).  Surface stations are located on the original trace with
physical offsets; fault stations are resolved to 0-based global fault indices
in the generated solver station file.  The generator also prints strike, dip
azimuth, hanging-wall side and the local coordinate origin, and stores
`trace_order = "along_strike"`, `strike_deg`, `dip_azimuth_deg` and
`hanging_wall_side` in `fault_coord_1.nc`; the shallow-scaling floor is
`max(depth_scale_min_fraction, dz/depth_scale_limit)`.  The current stress
check gives max `Ts/(mu_s|Tn|) = 0.9284` outside the nucleation transition.

## Saving rupture sources as NetCDF

After a dynamic run, convert the fault output to the discrete angle-mode
moment-source NetCDF format read directly by `cgfd3d-cuda` (and by
`source.file` in `cgfd3d-dynamic-cuda`):

```bash
python3 preprocess/prep_source/gen_source_nc_from_fault.py \
  --config preprocess/config_tangshan.json \
  --output preprocess/source_tangshan.nc \
  --time-stride 3 --time-length 5.0 \
  --subfault-strike-points 10 --subfault-dip-points 10
```

Each active subfault (`Init_t0 > 0`) becomes one point source with
`strike/dip` from the geometry vectors, `mu = rho * vs^2`, `A` equal to the
subfault physical surface area, and `D/rake` sampled from `Vs1/Vs2` starting
at its rupture time.  Coordinates are the local fault-geometry physical
coordinates (`z` upward) by default; pass `--coordinate-frame utm` to export
UTM coordinates (relative to the first trace point unless `--origin-x/-y`
are given) with the global strike angle.  Generated files are written as
`(number, time)` arrays with `mechanism_type = 1`.

The one-step Python export (`post.creat_value_file`) reads
`fault_i*.nc`, `fault_coord_*.nc` and `init_stress_*.nc` directly and writes
both a high-precision legacy `.src` file and a JSON source in the
`cgfd3d` `source.json` schema (plus a lat/lon sidecar).  Subfault slip rate
is the block mean, area is the block sum of `jac * dh^2`, rake uses
cumulative `Slip1/Slip2`, rupture time uses `Init_t0`, and coordinates are
written in the wavefield grid frame from `grid.origin`
(`{utm_x, utm_y, azimuth}`, default `(0, 0, 0)`); the exporter checks that
all subfault centers are inside the wavefield grid bounds:

```python
from post import creat_value_file
creat_value_file(
    "preprocess/config_tangshan.json", "output_tangshan",
    src_path="output_tangshan/tangshan_source.src",
    json_path="output_tangshan/tangshan_source.json",
)
```

## TPV example case

`preprocess/config.json` is a self-consistent TPV-style vertical planar fault
case:

- grid `100 x 460 x 230` (100 m spacing), `grid.type = "fault_plane"`, fault at
  `x = 0` (`x_index = 50`);
- 30-layer CFSPML on both x faces, both y ends, and the bottom; free top;
- homogeneous half-space `rho = 2670`, `vp = 6000`, `vs = 3464`;
- 40 km x 20 km fault plane (400 x 200 points), embedded with 30-point PML
  margins in y and bottom;
- initial stress `Sv = 120 MPa`, `SH = 1.88 Sv`, `Sh = 0.38 Sv`,
  `stress_axis_order = "physical"` (`diag(SH, Sh, Sv)`), strike 120°,
  shallow scaling floor `0.05`;
- friction slip region `j = 50..350`, `k = 50..200` (1-based local
  fault-plane indices): `mu_s = 0.94` (max `Ts/(mu_s|Tn|) = 0.923`),
  `mu_d = 0.24`, `Dc = 0.2 m`, locked `mu_s = 1500` outside;
- circular nucleation patch radius 1 km at local `(j, k) = (200, 150)` with
  15-layer cosine transition;
- `dt = 0.004 s`, 2500 steps (10 s); free-surface velocity snapshot every
  100 steps and fault output every `io_skip = 100` steps.

Generate the station and fault inputs from the repository root:

```bash
python3 preprocess/prep_station/gen_station.py
python3 preprocess/prep_fault/gen_fault_plane.py
```

The fault generator reads all parameters from
`preprocess/prep_fault/config.json` and writes:

- `preprocess/fault_plane/fault_coord_1.nc` (including `vec_n/vec_m/vec_l`
  and `jac`);
- `preprocess/fault_plane/init_stress_1.nc`;
- `preprocess/fault_station.json`.

The fault-station coordinates in `prep_fault/config.json` and
`fault_stations` use the legacy 1-based fault-plane convention; the generator
converts them to the 0-based global wavefield indices required by the solver
by subtracting one and adding the configured `j_offset`/`k_offset` (30 each).

Then run the solver and plot the final free-surface snapshot:

```bash
python3 -m cgfd3d preprocess/config.json
python3 post/plot_example.py
python3 post/plot_rupture.py preprocess/config.json
```

## Tools

- `prep_fault/gen_fault_plane.py`: config-driven planar (TPV) fault geometry,
  initial stress/friction, and fault-station generator.
- `prep_fault/gen_fault_tangshan.py`: Tangshan non-planar fault generator
  reading a surface trace and dip profile.
- `prep_fault/config.json`: TPV fault geometry, friction, initial-stress,
  nucleation, and station parameters.
- `config_tangshan.json`: single Tangshan case configuration (solver
  sections plus the `preprocess` section used by the Tangshan generators).
- `prep_source/gen_source_nc_from_fault.py`: converts dynamic fault output
  into a discrete NetCDF source for `cgfd3d-cuda`.
- `prep_station/gen_station.py`, `gen_station_tangshan.py`: generate surface
  station JSON files for the TPV and Tangshan examples.
- `prepare_physical_coordinates.py`: converts 3-D depth points
  (`x y z flag`, flag 1 = depth below the free surface) to absolute physical
  `z` and checks them against the grid.
- `prep_grid/`, `prep_medium/`, `prep_source/`: optional tools for
  curvilinear grids, layered/imported media, and external sources.

## Physical-coordinate preparation

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid preprocess/config.json points.dat \
  --converted-out converted_points.dat \
  --log-out prepare_physical_coordinates.log
```

## Post-processing

Individual plots can be produced from the example output with:

```bash
python3 -c "from post import draw_snap; draw_snap('preprocess/config.json', 'output', id=1, varnm='Vx', ns=1, ne=25, slice_axis='z', slice_index=-1, save_dir='post', clrmp='seismic')"
python3 -c "from post import draw_grid_coord; draw_grid_coord('output', flag_print=0)"
python3 -c "from post import draw_media; draw_media('output', varnm='Vp', flag_print=0)"
python3 -c "from post import draw_seismo_recv; draw_seismo_recv('preprocess/config.json', 'output', varnm='Vx')"
```
