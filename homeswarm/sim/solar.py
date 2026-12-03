"""Sun position, Erbs decomposition and isotropic transposition to vertical façades (docs/15 §3)."""

from __future__ import annotations

import jax.numpy as jnp

DEG = jnp.pi / 180.0
SOLAR_CONST = 1367.0
GROUND_ALBEDO = 0.2

# outward normals (east, north) for façades N, E, S, W
_NORMALS = jnp.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])


def sun_vector(doy, local_hour, lat_deg, lon_deg):
    """Unit vector (east, north, up) of the sun. Local time is UTC+7 (WIB)."""
    decl = 23.45 * DEG * jnp.sin(2 * jnp.pi * (284.0 + doy) / 365.0)
    solar_hour = local_hour + (lon_deg - 105.0) / 15.0
    omega = 15.0 * DEG * (solar_hour - 12.0)
    phi = lat_deg * DEG
    up = jnp.sin(phi) * jnp.sin(decl) + jnp.cos(phi) * jnp.cos(decl) * jnp.cos(omega)
    east = -jnp.cos(decl) * jnp.sin(omega)
    north = jnp.cos(phi) * jnp.sin(decl) - jnp.sin(phi) * jnp.cos(decl) * jnp.cos(omega)
    return east, north, up


def erbs(ghi, cosz):
    """Split GHI into (DNI, DHI) with the Erbs correlation."""
    cz = jnp.maximum(cosz, 0.065)
    kt = jnp.clip(ghi / (SOLAR_CONST * cz), 0.0, 1.0)
    kd = jnp.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        jnp.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4, 0.165),
    )
    dhi = kd * ghi
    dni = jnp.where(cosz > 0.065, (ghi - dhi) / cz, 0.0)
    return dni, dhi


def vertical_irradiance(ghi, doy, local_hour, lat_deg, lon_deg):
    """Irradiance on vertical N/E/S/W façades, W/m² → shape [4]."""
    east, north, up = sun_vector(doy, local_hour, lat_deg, lon_deg)
    dni, dhi = erbs(ghi, up)
    cos_inc = jnp.maximum(_NORMALS[:, 0] * east + _NORMALS[:, 1] * north, 0.0) * (up > 0)
    return dni * cos_inc + 0.5 * dhi + 0.5 * GROUND_ALBEDO * ghi
