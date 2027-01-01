"""Unit test for the trace-order = strike convention (forward/reverse trace)."""
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cgfd3d.coords import local2utm
from preprocess.prep_fault.gen_fault_tangshan import (
    build_tangshan_inputs,
    load_config,
)

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / "preprocess" / "config_tangshan.json"
_TRACE = (
    _ROOT / "preprocess" / "prep_fault" / "data"
    / "tangshan_strike_reverse.txt"
)


class TangshanOrderTests(unittest.TestCase):
    def test_merged_config_physical_inputs_resolve(self):
        raw = load_config(_CONFIG)
        _, _, _, _, stations, meta, _ = build_tangshan_inputs(raw)
        self.assertEqual(meta["grid_shape"], [200, 1007, 310])
        self.assertEqual(meta["x_index"], 99)
        self.assertEqual(meta["fault_grid"], [100, 906, 100, 309])
        self.assertEqual(meta["slip_region_global"], [100, 906, 100, 309])
        self.assertEqual(meta["nucleation_center_global"], [706, 209])
        self.assertEqual(
            [(st["y"], st["z"]) for st in stations["stations"]],
            [(806.0, 199.0), (606.0, 199.0),
             (406.0, 199.0), (206.0, 199.0)],
        )

    def test_forward_reverse_geometry_mirror(self):
        raw = load_config(_CONFIG)
        lines = [ln for ln in _TRACE.read_text().splitlines() if ln.strip()]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fwd_file = tmp / "fwd.txt"
            rev_file = tmp / "rev.txt"
            fwd_file.write_text("\n".join(lines) + "\n")
            rev_file.write_text("\n".join(reversed(lines)) + "\n")
            cfg_fwd = copy.deepcopy(raw)
            cfg_rev = copy.deepcopy(raw)
            for cfg, path in ((cfg_fwd, fwd_file), (cfg_rev, rev_file)):
                pre = cfg["preprocess"]
                pre["surface"]["strike_file"] = str(path)
                pre["friction"]["mu_s"] = 0.76
                pre["friction"]["mu_d"] = 0.275
                pre["nucleation"]["center"] = {
                    "along_strike_distance_m": 20000.0,
                    "depth_m": 9000.0,
                }
            cfg_fwd["preprocess"]["surface"]["strike_estimate_deg"] = 40.7
            cfg_rev["preprocess"]["surface"]["strike_estimate_deg"] = 220.7
            xf, yf, zf, _, _, mf, _ = build_tangshan_inputs(cfg_fwd)
            xr, yr, zr, _, _, mr, _ = build_tangshan_inputs(cfg_rev)

        strike_f = mf["strike_deg"]
        strike_r = mr["strike_deg"]
        diff = (strike_r - strike_f) % 360.0
        self.assertAlmostEqual(diff, 180.0, places=6)
        dip_diff = (mr["dip_azimuth_deg"] - mf["dip_azimuth_deg"]) % 360.0
        self.assertAlmostEqual(dip_diff, 180.0, places=6)
        # Dip unit vectors point to opposite physical sides (hanging wall
        # flips between the two trace orderings).
        def dip_vec(meta):
            az = np.radians(meta["dip_azimuth_deg"])
            return np.array([np.sin(az), np.cos(az)])
        self.assertAlmostEqual(float(np.dot(dip_vec(mf), dip_vec(mr))),
                               -1.0, places=6)
        # Convert both surfaces back to UTM; align reversed j ordering and
        # verify the surface is mirrored about the trace at every depth.
        uf_x, uf_y = local2utm(
            xf.numpy(), yf.numpy(), mf["ref_utmx0"], mf["ref_utmy0"],
            mf["strike_estimate_deg"],
        )
        ur_x, ur_y = local2utm(
            xr.numpy(), yr.numpy(), mr["ref_utmx0"], mr["ref_utmy0"],
            mr["strike_estimate_deg"],
        )
        # Reverse j so both cover the same physical along-strike positions.
        urg_x = ur_x[:, ::-1]
        urg_y = ur_y[:, ::-1]
        top_f = (-1, slice(None))
        top_r = (-1, slice(None))
        self.assertLess(
            float(np.max(np.abs(uf_x[top_f] - urg_x[top_r]))), 1.0e-2
        )
        self.assertLess(
            float(np.max(np.abs(uf_y[top_f] - urg_y[top_r]))), 1.0e-2
        )
        # Offset from each top-trace point: forward + reversed ~= 0 (mirror).
        off_fx = uf_x - uf_x[top_f][None, :]
        off_fy = uf_y - uf_y[top_f][None, :]
        off_rx = urg_x - urg_x[top_r][None, :]
        off_ry = urg_y - urg_y[top_r][None, :]
        # Use interior depth rows to avoid padding edge effects.
        mid = slice(20, xf.shape[0] - 20)
        self.assertLess(float(np.max(np.abs(off_fx[mid] + off_rx[mid]))),
                        1.0)
        self.assertLess(float(np.max(np.abs(off_fy[mid] + off_ry[mid]))),
                        1.0)
        self.assertLess(float(np.max(np.abs(zf.numpy()[:, ::-1]
                                             - zr.numpy()))), 1.0e-3)


if __name__ == "__main__":
    unittest.main()
