"""Unit tests for cgfd3d.coords coordinate transforms."""
import math
import unittest

import numpy as np

from cgfd3d.coords import (
    ELLIPSOIDS,
    grid2local,
    ll2utm,
    local2grid,
    local2utm,
    utm2ll,
    utm2local,
)


class CoordTests(unittest.TestCase):
    def test_ll_utm_roundtrip_all_ellipsoids(self):
        lat = np.array([39.863, 39.746, 39.0, 41.0])
        lon = np.array([118.458, 118.301, 117.5, 119.0])
        for ellipsoid in ELLIPSOIDS:
            x, y = ll2utm(lat, lon, 50, ellipsoid)
            la, lo = utm2ll(x, y, 50, ellipsoid)
            x2, y2 = ll2utm(la, lo, 50, ellipsoid)
            self.assertLess(float(np.max(np.hypot(x2 - x, y2 - y))), 1.0e-3)
            self.assertLess(float(np.max(np.abs(la - lat))), 1.0e-8)
            self.assertLess(float(np.max(np.abs(lo - lon))), 1.0e-8)

    def test_utm_local_roundtrip_and_reversed_strike(self):
        refx, refy = 624690.253843653, 4413126.310209595
        x = np.array([624700.0, 626000.0, 623000.0])
        y = np.array([4413200.0, 4415000.0, 4411000.0])
        for strike in (220.0, 45.0, 225.0):
            lx, ly = utm2local(x, y, refx, refy, strike)
            ux, uy = local2utm(lx, ly, refx, refy, strike)
            self.assertLess(float(np.max(np.hypot(ux - x, uy - y))), 1.0e-3)
            # Strike S+180 reverses local axes but returns the same UTM point.
            lx2, ly2 = utm2local(x, y, refx, refy, strike + 180.0)
            ux2, uy2 = local2utm(lx2, ly2, refx, refy, strike + 180.0)
            self.assertLess(float(np.max(np.hypot(ux2 - x, uy2 - y))), 1.0e-3)
            np.testing.assert_allclose(lx2, -lx, atol=1.0e-6)
            np.testing.assert_allclose(ly2, -ly, atol=1.0e-6)
            # The hanging-wall (+x local) side flips for reversed strike.
            self.assertTrue(np.all(lx * lx2 <= 0.0))

    def test_local_grid_roundtrip(self):
        gx0, gy0, gaz = 500000.0, 4400000.0, 35.0
        lx = np.array([0.0, 1200.0, -2100.0])
        ly = np.array([0.0, 500.0, 19400.0])
        lz = np.array([0.0, -1500.0, -20000.0])
        gx, gy, gz = local2grid(lx, ly, lz, gx0, gy0, gaz)
        lx2, ly2, lz2 = grid2local(gx, gy, gz, gx0, gy0, gaz)
        self.assertLess(float(np.max(np.abs(lx2 - lx))), 1.0e-3)
        self.assertLess(float(np.max(np.abs(ly2 - ly))), 1.0e-3)
        self.assertLess(float(np.max(np.abs(lz2 - lz))), 1.0e-6)
        # Composed local frame with local origin/strike.
        rx, ry, rs = 624690.253843653, 4413126.310209595, 220.0
        gx2, gy2, gz2 = local2grid(
            lx, ly, lz, gx0, gy0, gaz,
            local_origin_utm_x=rx, local_origin_utm_y=ry,
            local_strike_deg=rs,
        )
        lx3, ly3, lz3 = grid2local(
            gx2, gy2, gz2, gx0, gy0, gaz,
            local_origin_utm_x=rx, local_origin_utm_y=ry,
            local_strike_deg=rs,
        )
        self.assertLess(float(np.max(np.abs(lx3 - lx))), 1.0e-3)
        self.assertLess(float(np.max(np.abs(ly3 - ly))), 1.0e-3)
        # Identity when grid origin/azimuth equal the local frame.
        ix, iy, iz = local2grid(
            lx, ly, lz, rx, ry, rs,
            local_origin_utm_x=rx, local_origin_utm_y=ry,
            local_strike_deg=rs,
        )
        self.assertLess(float(np.max(np.abs(ix - lx))), 1.0e-6)
        self.assertLess(float(np.max(np.abs(iy - ly))), 1.0e-6)
        self.assertLess(float(np.max(np.abs(iz - lz))), 1.0e-6)

    def test_default_grid_origin_identity(self):
        lx, ly, lz = 100.0, -50.0, -2000.0
        gx, gy, gz = local2grid(lx, ly, lz, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(gx, lx)
        self.assertAlmostEqual(gy, ly)
        self.assertAlmostEqual(gz, lz)


if __name__ == "__main__":
    unittest.main()
