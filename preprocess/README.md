# cgfd3d-dynamic-cuda Preprocessing

`preprocess/` contains the example dynamic-rupture case and its input
generators.  The generated binary inputs (fault geometry/stress NetCDF files)
and solver outputs are ignored by git and must be regenerated before a run.

## Complete example case

`preprocess/config.json` is a self-consistent TPV-style vertical planar fault
case:

- grid `100 x 460 x 230` (100 m spacing), `grid.type = "fault_plane"`, fault at
  `x = 0` (`x_index = 50`);
- 30-layer CFSPML on both x faces, both y ends, and the bottom; free top;
- homogeneous half-space `rho = 2670`, `vp = 6000`, `vs = 3464`;
- 40 km x 20 km fault plane (400 x 200 points), embedded with 30-point PML
  margins in y and bottom;
- initial stress `Sv = 120 MPa`, `SH = 1.88 Sv`, `Sh = 0.38 Sv`, strike 120°;
- friction slip region `j = 50..350`, `k = 50..200` (1-based local
  fault-plane indices): `mu_s = 0.26`, `mu_d = 0.24`, `Dc = 0.2 m`, locked
  `mu_s = 1500` outside;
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

- `preprocess/fault_plane/fault_coord_1.nc`;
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
```

## Tools

- `prep_fault/gen_fault_plane.py`: config-driven planar fault geometry,
  initial stress/friction, and fault-station generator.
- `prep_fault/config.json`: fault geometry, wavefield offsets, friction,
  initial stress, nucleation, and fault-station parameters.
- `prep_station/gen_station.py`: generates the surface station line crossing
  the fault (`preprocess/station.json`).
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
