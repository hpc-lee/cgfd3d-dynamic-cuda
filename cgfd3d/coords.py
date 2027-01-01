"""Coordinate transforms for dynamic-fault and wavefield grids.

The module is self-contained (NumPy only) and uses the following conventions:

* UTM coordinates are ``(easting x, northing y)`` in metres for an explicit
  UTM zone and ellipsoid; the central meridian is ``(zone - 1)*6 - 177`` deg.
* Local fault coordinates use the trace reference point as origin, the local
  ``y`` axis along the strike azimuth ``S`` (clockwise from north), the local
  ``x`` axis along ``S + 90`` deg, and ``z`` upward (signed elevation relative
  to the free surface, negative below it).
* Wavefield grid coordinates use the configured grid origin ``(utm_x, utm_y)``
  and grid azimuth ``A`` with the same axis convention: grid ``y`` along
  ``A`` and grid ``x`` along ``A + 90`` deg.  ``z`` is the signed elevation
  relative to the free surface, identical to the solver's wavefield ``z``.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

ELLIPSOIDS = {
    "bessel1841": (6377397.155, 1.0 / 299.1528128),
    "wgs84": (6378137.0, 1.0 / 298.257223563),
    "grs80": (6378137.0, 1.0 / 298.257222101),
    "clarke1866": (6378206.4, 1.0 / 294.9786982),
}


def _ellipsoid(name: str) -> Tuple[float, float]:
    key = str(name).strip().lower()
    if key not in ELLIPSOIDS:
        raise ValueError(
            f"unknown ellipsoid {name!r}; expected one of "
            + ", ".join(sorted(ELLIPSOIDS))
        )
    return ELLIPSOIDS[key]


def _scalar_or_array(value, like):
    arr = np.asarray(value)
    if np.ndim(like) == 0:
        return float(arr.reshape(-1)[0])
    return arr


def ll2utm(lat, lon, zone: int, ellipsoid: str = "bessel1841"):
    """Project latitude/longitude (degrees) to UTM ``(x, y)`` metres.

    ``zone`` is the UTM zone number (1..60; negative values select the
    southern hemisphere).  Latitude south of the equator automatically adds
    the southern false northing.
    """
    a, f = _ellipsoid(ellipsoid)
    zone_i = int(zone)
    south = zone_i < 0 or np.any(np.asarray(lat) < 0.0)
    zone_abs = abs(zone_i)
    if not (1 <= zone_abs <= 60):
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")
    e2 = f * (2.0 - f)
    k0 = 0.9996
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    lon0 = np.radians((zone_abs - 1) * 6 - 180 + 3)
    sin_lat = np.sin(lat_r)
    cos_lat = np.cos(lat_r)
    tan_lat = np.tan(lat_r)
    n = a / np.sqrt(1.0 - e2 * sin_lat ** 2)
    t = tan_lat ** 2
    c = e2 / (1.0 - e2) * cos_lat ** 2
    aa = cos_lat * (lon_r - lon0)
    e4, e6 = e2 * e2, e2 * e2 * e2
    m = a * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0)
        * np.sin(2.0 * lat_r)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat_r)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat_r)
    )
    x = k0 * n * (
        aa + (1.0 - t + c) * aa ** 3 / 6.0
        + (5.0 - 18.0 * t + t * t + 72.0 * c - 58.0 * e2)
        * aa ** 5 / 120.0
    ) + 500000.0
    y = k0 * (
        m + n * tan_lat * (
            aa ** 2 / 2.0
            + (5.0 - t + 9.0 * c + 4.0 * c * c) * aa ** 4 / 24.0
            + (61.0 - 58.0 * t + t * t + 600.0 * c - 330.0 * e2)
            * aa ** 6 / 720.0
        )
    )
    if south:
        y = y + 10000000.0
    return _scalar_or_array(x, lat), _scalar_or_array(y, lat)


def utm2ll(x, y, zone: int, ellipsoid: str = "bessel1841",
           south: bool = False):
    """Inverse UTM projection returning latitude/longitude in degrees."""
    a, f = _ellipsoid(ellipsoid)
    zone_i = int(zone)
    south = bool(south) or zone_i < 0
    zone_abs = abs(zone_i)
    if not (1 <= zone_abs <= 60):
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = math.radians((zone_abs - 1) * 6 - 180 + 3)
    x = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64) - (10000000.0 if south else 0.0)
    xx = x - 500000.0
    e4, e6 = e2 * e2, e2 * e2 * e2
    m = yy / k0
    mu = m / (a * (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1 ** 3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1 ** 2 / 16.0 - 55.0 * e1 ** 4 / 32.0)
        * np.sin(4.0 * mu)
        + (151.0 * e1 ** 3 / 96.0) * np.sin(6.0 * mu)
        + (1097.0 * e1 ** 4 / 512.0) * np.sin(8.0 * mu)
    )
    sin1 = np.sin(phi1)
    cos1 = np.cos(phi1)
    tan1 = np.tan(phi1)
    t1 = tan1 ** 2
    c1 = ep2 * cos1 ** 2
    n1 = a / np.sqrt(1.0 - e2 * sin1 ** 2)
    r1 = a * (1.0 - e2) / (1.0 - e2 * sin1 ** 2) ** 1.5
    d = xx / (n1 * k0)
    lat = phi1 - (n1 * tan1 / r1) * (
        d ** 2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 ** 2 - 9.0 * ep2)
        * d ** 4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 ** 2
           - 252.0 * ep2 - 3.0 * c1 ** 2) * d ** 6 / 720.0
    )
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d ** 3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 ** 2 + 8.0 * ep2
           + 24.0 * t1 ** 2) * d ** 5 / 120.0
    ) / cos1
    lat_deg = np.degrees(lat)
    lon_deg = np.degrees(lon)
    # Newton refinement against the forward series ensures machine-precision
    # inverse consistency (< 1 mm round-trip) even near zone edges.
    lat_r = np.array(lat_deg, dtype=np.float64, copy=True)
    lon_r = np.array(lon_deg, dtype=np.float64, copy=True)
    for _ in range(5):
        xf, yf = ll2utm(lat_r, lon_r, zone_abs, ellipsoid)
        if np.ndim(xf) == 0:
            xf = np.asarray(xf, dtype=np.float64)
            yf = np.asarray(yf, dtype=np.float64)
        rx = x - xf
        ry = (yy + (10000000.0 if south else 0.0)) - yf
        if np.max(np.abs(rx)) < 1.0e-9 and np.max(np.abs(ry)) < 1.0e-9:
            break
        h = 1.0e-5
        xdl, ydl = ll2utm(lat_r + h, lon_r, zone_abs, ellipsoid)
        xdt, ydt = ll2utm(lat_r, lon_r + h, zone_abs, ellipsoid)
        xdl0, ydl0 = ll2utm(lat_r, lon_r, zone_abs, ellipsoid)
        j11 = (np.asarray(xdl) - np.asarray(xdl0)) / h
        j21 = (np.asarray(ydl) - np.asarray(ydl0)) / h
        j12 = (np.asarray(xdt) - np.asarray(xdl0)) / h
        j22 = (np.asarray(ydt) - np.asarray(ydl0)) / h
        det = j11 * j22 - j12 * j21
        dlat = (rx * j22 - ry * j12) / det
        dlon = (-rx * j21 + ry * j11) / det
        lat_r = lat_r + dlat
        lon_r = lon_r + dlon
    return _scalar_or_array(lat_r, x), _scalar_or_array(lon_r, x)


def utm2local(x, y, ref_utm_x: float, ref_utm_y: float,
              strike_deg: float):
    """Rotate UTM offsets into the local strike frame.

    Local ``y`` points along the strike azimuth ``strike_deg`` (clockwise
    from north), local ``x`` along ``strike_deg + 90`` deg.
    """
    dx = np.asarray(x, dtype=np.float64) - float(ref_utm_x)
    dy = np.asarray(y, dtype=np.float64) - float(ref_utm_y)
    s = math.radians(float(strike_deg))
    c, sn = math.cos(s), math.sin(s)
    lx = c * dx - sn * dy
    ly = sn * dx + c * dy
    return _scalar_or_array(lx, x), _scalar_or_array(ly, x)


def local2utm(x_local, y_local, ref_utm_x: float, ref_utm_y: float,
              strike_deg: float):
    """Inverse of :func:`utm2local`."""
    lx = np.asarray(x_local, dtype=np.float64)
    ly = np.asarray(y_local, dtype=np.float64)
    s = math.radians(float(strike_deg))
    c, sn = math.cos(s), math.sin(s)
    dx = c * lx + sn * ly
    dy = -sn * lx + c * ly
    ux = dx + float(ref_utm_x)
    uy = dy + float(ref_utm_y)
    return _scalar_or_array(ux, x_local), _scalar_or_array(uy, x_local)


def local2grid(x_local, y_local, z_local,
               grid_origin_utm_x: float, grid_origin_utm_y: float,
               grid_azimuth_deg: float,
               local_origin_utm_x: float = 0.0,
               local_origin_utm_y: float = 0.0,
               local_strike_deg: float = 0.0):
    """Convert local coordinates to wavefield grid coordinates.

    ``grid_origin_utm_x/y`` is the UTM position of the grid coordinate origin
    and ``grid_azimuth_deg`` is the azimuth of the grid ``y`` axis (clockwise
    from north).  The optional local frame parameters identify the origin and
    strike of the input local frame (defaults 0/0/0, where the two frames
    coincide when the grid origin/azimuth are also zero).  ``z`` is the signed
    elevation relative to the free surface (negative below it) and is passed
    through unchanged.
    """
    ux, uy = local2utm(x_local, y_local,
                       local_origin_utm_x, local_origin_utm_y,
                       local_strike_deg)
    gx, gy = utm2local(ux, uy, grid_origin_utm_x, grid_origin_utm_y,
                       grid_azimuth_deg)
    return gx, gy, np.asarray(z_local).copy() if np.ndim(z_local) else float(z_local)


def grid2local(x_grid, y_grid, z_grid,
               grid_origin_utm_x: float, grid_origin_utm_y: float,
               grid_azimuth_deg: float,
               local_origin_utm_x: float = 0.0,
               local_origin_utm_y: float = 0.0,
               local_strike_deg: float = 0.0):
    """Inverse of :func:`local2grid`."""
    ux, uy = local2utm(x_grid, y_grid,
                       grid_origin_utm_x, grid_origin_utm_y,
                       grid_azimuth_deg)
    lx, ly = utm2local(ux, uy, local_origin_utm_x, local_origin_utm_y,
                       local_strike_deg)
    return lx, ly, np.asarray(z_grid).copy() if np.ndim(z_grid) else float(z_grid)


__all__ = [
    "ELLIPSOIDS",
    "ll2utm",
    "utm2ll",
    "utm2local",
    "local2utm",
    "local2grid",
    "grid2local",
]
