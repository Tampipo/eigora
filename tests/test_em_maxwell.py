# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest
from scipy.special import hankel1

from eigora.em import (
    Field,
    Slit,
    magnetic_field,
    plane_wave,
    poynting,
    propagate,
)
from eigora.functions import sinc
from eigora.grids import Axis, GridND

K = 2 * np.pi  # wavelength 1
LINE = GridND.line(-15.0, 15.0, 1201, name="x")
DEPTH = 2.0  # of the complex sources below; their beams have a waist of about 0.8


def line_beam(polarisation: str, x: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact E and B of a beam that does not depend on y: the wave of a line source
    placed at a complex position. B or E is along y, the other follows from Maxwell.
    """
    z = z + 1.0 - 1j * DEPTH
    r = np.sqrt(x**2 + z**2)
    along_y = hankel1(0, K * r) * np.exp(-K * DEPTH)
    slope = -K * hankel1(1, K * r) * np.exp(-K * DEPTH) / r
    zero = np.zeros_like(along_y)
    curl = np.stack([-slope * z, zero, slope * x])
    y_only = np.stack([zero, along_y, zero])
    return (curl * 1j / K, y_only) if polarisation == "TM" else (y_only, curl / (1j * K))


def dipole_beam(plane: GridND, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Same in space: the exact wave of a dipole placed at a complex position."""
    x, y = plane.coordinates()
    z = np.full(plane.shape, z + 1.0 - 1j * DEPTH)
    r = np.sqrt(x**2 + y**2 + z**2)
    n = np.stack([x / r, y / r, z / r])
    p = np.multiply.outer([1.0, 0.5j, 0.3], np.ones(plane.shape))
    wave = np.exp(1j * K * r - K * DEPTH) / r
    across = np.cross(n, p, axis=0)
    along = 3 * n * np.sum(n * p, axis=0) - p
    electric = (K**2 * np.cross(across, n, axis=0) + along * (1 / r**2 - 1j * K / r)) * wave
    return electric, K**2 * across * (1 - 1 / (1j * K * r)) * wave


def on_the_screen(electric: np.ndarray, grid: GridND) -> Field:
    # E_z is left out on purpose: the field after the plane must not need it.
    return Field(electric * np.array([1, 1, 0]).reshape(3, *[1] * grid.ndim), grid, K)


def error(found: Field, exact: np.ndarray) -> float:
    return np.abs(found.values - exact).max() / np.abs(exact).max()


# -- E and B after the plane -------------------------------------------------


@pytest.mark.parametrize("polarisation", ["TE", "TM"])
@pytest.mark.parametrize("distance", [0.0, 0.02, 0.3, 4.0, 10.0])
def test_a_beam_uniform_along_y_solves_maxwell_equations(polarisation, distance):
    start = on_the_screen(line_beam(polarisation, LINE.x, 0.0)[0], LINE)
    electric, magnetic = line_beam(polarisation, LINE.x, distance)
    assert error(propagate(start, distance), electric) < 1e-4
    assert error(magnetic_field(start, distance), magnetic) < 1e-4


@pytest.mark.parametrize("distance", [0.0, 0.05, 0.4, 5.0])
def test_a_beam_in_space_solves_maxwell_equations(distance):
    plane = GridND.cube(6.0, 121, ndim=2, names=["x", "y"])
    start = on_the_screen(dipole_beam(plane, 0.0)[0], plane)
    electric, magnetic = dipole_beam(plane, distance)
    assert error(propagate(start, distance), electric) < 1e-4
    assert error(magnetic_field(start, distance), magnetic) < 1e-4


def test_x_and_y_play_the_same_part():
    # The same beam turned by 90 degrees around z: x becomes y, y becomes -x.
    turned = GridND.line(-15.0, 15.0, 1201, name="y")
    values = line_beam("TE", LINE.x, 0.0)[0] + line_beam("TM", LINE.x, 0.0)[0]
    start = on_the_screen(values, LINE)
    turned_start = Field(np.stack([-start.values[1], start.values[0], start.values[2]]), turned, K)
    for method in (propagate, magnetic_field):
        x, y, z = method(start, 0.5).values
        np.testing.assert_allclose(method(turned_start, 0.5).values, [-y, x, z], atol=1e-12)


# At 0.05, two samples away from a sharp edge, what is left is the sampling of that edge.
@pytest.mark.parametrize("distance, tolerance", [(0.05, 1e-2), (1.0, 1e-3), (20.0, 1e-3)])
@pytest.mark.parametrize("x0", [0.0, 11.0])
def test_behind_a_slit_the_fields_are_the_sum_of_their_plane_waves(distance, tolerance, x0):
    # Sharp edges, waves leaving at every angle, and a slit close to the side of the window.
    behind = Slit(2.0, x0=x0).transmit(plane_wave(LINE, K, polarisation=(1, 1, 0)))
    x = LINE.x[::20] - x0
    u = (np.arange(20_000) + 0.5) / 20_000

    def total(alpha, gamma, weights):
        # d alpha / gamma has no singularity in these variables.
        spectrum = 2 * sinc(alpha) * weights / (2 * np.pi)
        amplitudes = [-alpha * spectrum, -(gamma**2) / K * spectrum, K * spectrum]
        return np.exp(1j * np.outer(x, alpha) + 1j * gamma * distance) @ np.transpose(amplitudes)

    angle, rapidity = np.pi * (u - 0.5), 5 * u
    expected = total(K * np.sin(angle), K * np.cos(angle), np.pi / u.size) + sum(
        total(side * K * np.cosh(rapidity), 1j * K * np.sinh(rapidity), -5j / u.size) for side in (-1, 1)
    )
    electric, magnetic = propagate(behind, distance).values, magnetic_field(behind, distance).values
    found = np.stack([electric[2], magnetic[0], magnetic[1]], axis=-1)[::20]
    assert np.abs(found - expected).max() < tolerance * np.abs(expected).max()


@pytest.mark.parametrize("method", [propagate, magnetic_field])
def test_an_axis_of_distances_gives_the_map_of_a_polarised_wave(method):
    behind = Slit(2.0).transmit(plane_wave(LINE, K, polarisation=(1, 1j, 0)))
    region = method(behind, Axis(0.0, 4.0, 5, name="z"))
    assert region.values.shape == (3, 1201, 5)
    np.testing.assert_allclose(region.values[..., 3], method(behind, 3.0).values)


def test_a_scalar_wave_has_no_magnetic_field():
    with pytest.raises(ValueError, match="polarisation"):
        magnetic_field(plane_wave(LINE, K), 1.0)


# -- energy ------------------------------------------------------------------


def test_a_plane_wave_carries_its_intensity_along_its_direction():
    box = GridND.cube(0.5, 5, ndim=3, names=["x", "y", "z"])
    direction, field = (0.6, 0, 0.8), (0.8, 0.3 - 0.5j, -0.6)
    electric = plane_wave(box, K, direction, field)
    magnetic = plane_wave(box, K, direction, np.cross(direction, field))
    flux = poynting(electric, magnetic)
    np.testing.assert_allclose(flux, np.multiply.outer(direction, electric.intensity()), atol=1e-12)


def test_the_flux_is_the_time_average_of_e_cross_b():
    start = on_the_screen(line_beam("TM", LINE.x, 0.0)[0], LINE)
    electric, magnetic = propagate(start, 1.0), magnetic_field(start, 1.0)
    times = np.linspace(0, electric.period, 32, endpoint=False)
    average = np.mean([np.cross(electric.at(t), magnetic.at(t), axis=0) for t in times], axis=0)
    np.testing.assert_allclose(poynting(electric, magnetic), average, atol=1e-12)


@pytest.mark.parametrize("polarisation", ["TE", "TM"])
def test_the_same_power_crosses_every_plane(polarisation):
    start = on_the_screen(line_beam(polarisation, LINE.x, 0.0)[0], LINE)
    power = [
        poynting(propagate(start, z), magnetic_field(start, z))[2].sum() for z in (0.0, 0.03, 1.0, 6.0)
    ]
    np.testing.assert_allclose(power, power[0], rtol=1e-4)


def test_an_evanescent_wave_carries_no_power_away_from_the_plane():
    ripple = np.exp(-((LINE.x / 5) ** 2) + 1.5j * K * LINE.x)
    start = Field(np.multiply.outer([0, 1, 0], ripple), LINE, K)
    along_x, _, along_z = poynting(propagate(start, 0.1), magnetic_field(start, 0.1))[:, 600]
    assert along_x > 0
    assert abs(along_z) < 1e-6 * along_x


def test_waves_of_different_grids_have_no_common_flux():
    wave = plane_wave(LINE, K, polarisation=(1, 1j, 0))
    other = plane_wave(GridND.line(-1.0, 1.0, 1201, name="x"), K, polarisation=(1, 1j, 0))
    with pytest.raises(ValueError, match="grid"):
        poynting(wave, other)
