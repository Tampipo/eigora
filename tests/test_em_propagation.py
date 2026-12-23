# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import Field, Slit, Slits, angular_spectrum, fraunhofer, fresnel, plane_wave, propagate
from eigora.functions import gaussian, sinc
from eigora.grids import Axis, GridND

K = 2 * np.pi  # c = 1 and wavelength 1, so omega and the wavenumber are both this
SCREEN = GridND.line(-15.0, 15.0, 1501, name="x")
X = SCREEN.x


def sum_of_plane_waves(width: float, x0: float, distance: float, x: np.ndarray) -> np.ndarray:
    """
    Field behind a slit, summing its known spectrum by quadrature: no FFT and no
    window. alpha = k sin(u) for the waves that travel, k cosh(u) for the others.
    """

    def total(alpha, weights):
        gamma = np.sqrt(K**2 - alpha**2 + 0j)
        spectrum = width * sinc(alpha * width / 2)
        waves = np.exp(1j * np.outer(x - x0, alpha) + 1j * gamma * distance)
        return waves @ (spectrum * weights) / (2 * np.pi)

    u = (np.arange(20_000) + 0.5) / 20_000
    angle = np.pi * (u - 0.5)
    rapidity = 5 * u
    travelling = total(K * np.sin(angle), K * np.cos(angle) * np.pi / u.size)
    evanescent = sum(
        total(side * K * np.cosh(rapidity), K * np.sinh(rapidity) * 5 / u.size) for side in (-1, 1)
    )
    return travelling + evanescent


def beam(waist: float, grid: GridND = SCREEN) -> Field:
    return Field(gaussian(grid.x, sigma=waist / np.sqrt(2)).astype(complex), grid, K)


def error(approximate: Field, exact: Field) -> float:
    return np.linalg.norm(approximate.values - exact.values) / np.linalg.norm(exact.values)


# -- plane waves and spectrum ------------------------------------------------


def test_a_plane_wave_travels_along_its_direction():
    grid = GridND.uniform([(-1, 1), (0, 2)], (21, 31), names=["x", "z"])
    x, z = grid.coordinates()
    wave = plane_wave(grid, K, (np.sin(0.3), 0, np.cos(0.3)))
    np.testing.assert_allclose(wave.values, np.exp(1j * K * (np.sin(0.3) * x + np.cos(0.3) * z)))


def test_the_spectrum_of_a_slit_is_a_sinc():
    alpha = np.linspace(-K, K, 101)
    behind = Slit(width=3.0).transmit(plane_wave(SCREEN, K))
    np.testing.assert_allclose(angular_spectrum(behind, alpha), 3 * sinc(alpha * 1.5), atol=2e-3)


def test_tilting_the_wave_shifts_the_spectrum():
    alpha = np.linspace(-K, K, 101)
    behind = Slit(width=3.0).transmit(plane_wave(SCREEN, K, (np.sin(0.4), 0, np.cos(0.4))))
    expected = 3 * sinc((alpha - K * np.sin(0.4)) * 1.5)
    np.testing.assert_allclose(angular_spectrum(behind, alpha), expected, atol=2e-3)


def test_the_spectrum_of_n_slits_has_the_grating_factor():
    alpha = np.linspace(0.1, K, 100)
    behind = Slits(n=5, width=0.6, spacing=2.0).transmit(plane_wave(SCREEN, K))
    grating = np.sin(5 * alpha) / np.sin(alpha)
    np.testing.assert_allclose(angular_spectrum(behind, alpha), 0.6 * sinc(0.3 * alpha) * grating, atol=5e-3)


def test_the_spectrum_in_a_plane_takes_one_wavenumber_per_axis():
    plane = GridND.uniform([(-4, 4), (-12, 12)], (161, 241), names=["x", "y"])
    x, y = plane.coordinates()
    field = Field(np.exp(-(x**2) - y**2 / 4 + 0j), plane, K)
    alpha, beta = np.linspace(-2, 2, 7), np.linspace(-1, 1, 5)
    expected = 2 * np.pi * np.exp(-(alpha[:, None] ** 2) / 4 - beta**2)
    np.testing.assert_allclose(angular_spectrum(field, alpha, beta), expected, atol=1e-6)


# -- exact propagation -------------------------------------------------------


@pytest.mark.parametrize("distance", [0.1, 0.5, 3.0, 20.0, 200.0])
@pytest.mark.parametrize("x0", [0.0, 11.0])
def test_the_field_is_the_sum_of_its_plane_waves(distance, x0):
    # Slit off centre and far away: what leaves the window must not come back in.
    behind = Slit(width=4.0, x0=x0).transmit(plane_wave(SCREEN, K))
    found = propagate(behind, distance).values[::25]
    expected = sum_of_plane_waves(4.0, x0, distance, X[::25])
    assert np.abs(found - expected).max() < 1e-3 * np.abs(expected).max()


@pytest.mark.parametrize("method", [propagate, fresnel])
@pytest.mark.parametrize("distance", [1e4, 7e4, 9e4, 3e5])
def test_a_wide_beam_does_not_need_samples_finer_than_the_wavelength(method, distance):
    # Real optics: a beam 200 wavelengths wide, sampled every 10 wavelengths.
    grid = GridND.line(-2000.0, 2000.0, 401, name="x")
    waist, rayleigh = 200.0, np.pi * 200.0**2
    intensity = method(beam(waist, grid), distance).intensity()
    on_axis = intensity[200] / beam(waist, grid).intensity()[200]
    assert on_axis == pytest.approx(1 / np.sqrt(1 + (distance / rayleigh) ** 2), rel=1e-3)


@pytest.mark.parametrize("distance", [1.0, 4.0, 15.0])
def test_on_the_axis_of_a_round_hole_the_field_has_a_closed_form(distance):
    # Only the wave straight ahead and the one from the rim: they interfere.
    plane, radius = GridND.cube(4.0, 241, ndim=2, names=["x", "y"]), 2.0
    rho = np.hypot(*plane.coordinates())
    hole = np.clip((radius - rho) / plane.axes[0].spacing + 0.5, 0, 1)
    found = propagate(Field(hole + 0j, plane, K), distance).values[120, 120]
    rim = np.hypot(distance, radius)
    expected = np.exp(1j * K * distance) - distance / rim * np.exp(1j * K * rim)
    assert abs(found - expected) < 5e-3


def test_detail_finer_than_the_wavelength_does_not_propagate():
    alpha = 1.5 * K
    ripple = Field(beam(5.0).values * np.exp(1j * alpha * X), SCREEN, K)
    centre = len(X) // 2
    decay = abs(propagate(ripple, 0.3).values[centre] / ripple.values[centre])
    assert decay == pytest.approx(np.exp(-np.sqrt(alpha**2 - K**2) * 0.3), rel=0.01)


def test_energy_is_conserved_while_the_beam_stays_in_the_window():
    start = beam(2.0)
    assert propagate(start, 20.0).intensity().sum() == pytest.approx(start.intensity().sum(), rel=1e-6)


def test_no_distance_changes_nothing():
    start = Slit(width=4.0).transmit(plane_wave(SCREEN, K))
    np.testing.assert_allclose(propagate(start, 0.0).values, start.values, atol=1e-12)


def test_an_axis_of_distances_gives_the_map_behind_the_plane():
    start = Slit(width=4.0).transmit(plane_wave(SCREEN, K))
    behind = propagate(start, Axis(0.0, 10.0, 5, name="z"))
    assert behind.grid.names == ("x", "z")
    np.testing.assert_allclose(behind.values[:, 2], propagate(start, 5.0).values)


def test_e_x_and_e_y_propagate_on_their_own():
    a, b = beam(2.0), beam(3.0)
    vector = Field(np.stack([a.values, b.values, 0 * a.values]), SCREEN, K)
    after = propagate(vector, 7.0).values
    np.testing.assert_allclose(after[0], propagate(a, 7.0).values, atol=1e-12)
    np.testing.assert_allclose(after[1], propagate(b, 7.0).values, atol=1e-12)


@pytest.mark.parametrize("method", [propagate, fresnel, fraunhofer])
def test_waves_are_only_followed_forwards(method):
    with pytest.raises(ValueError, match="distance"):
        method(beam(2.0), -1.0)


@pytest.mark.parametrize("method", [propagate, fresnel, fraunhofer])
def test_the_starting_field_lives_in_a_plane_of_constant_z(method):
    grid = GridND.uniform([(-1, 1), (0, 1)], 8, names=["x", "z"])
    with pytest.raises(ValueError, match="x and y"):
        method(plane_wave(grid, K), 1.0)


# -- approximations ----------------------------------------------------------


def test_a_gaussian_beam_spreads_as_predicted_by_fresnel():
    waist, distance = 1.5, 12.0
    rayleigh = np.pi * waist**2
    expected = waist * np.sqrt(1 + (distance / rayleigh) ** 2)
    intensity = fresnel(beam(waist), distance).intensity()
    width = 2 * np.sqrt(np.sum(X**2 * intensity) / np.sum(intensity))
    assert width == pytest.approx(expected, rel=1e-4)


def test_fresnel_needs_small_angles():
    # A narrower beam spreads over larger angles, at the same distance.
    wide, narrow = (error(fresnel(beam(w), 5.0), propagate(beam(w), 5.0)) for w in (3.0, 0.4))
    assert wide < 0.01 < 0.1 < narrow


def test_fraunhofer_is_the_fourier_transform_read_at_k_x_over_z():
    # Off-centre window and different axes: the phases have to follow.
    grid = GridND((Axis(-2, 5, 60, "x"), Axis(-3, 1, 41, "y")))
    x, y = grid.coordinates()
    start = Field(gaussian(x, 1.0, 0.8) * gaussian(y, -0.5, 0.6) * np.exp(1j * x), grid, 2 * np.pi)
    z = 30.0
    spectrum = angular_spectrum(start, *(start.omega * axis.values / z for axis in grid.axes))
    parabola = np.exp(1j * start.omega * (z + (x**2 + y**2) / (2 * z)))
    np.testing.assert_allclose(fraunhofer(start, z).values, spectrum * parabola / (1j * z), atol=1e-10)


def test_fraunhofer_shows_no_copies_of_the_pattern_close_to_the_slit():
    # A sampled field repeats its spectrum every 2 pi / dx: here, every 2 along x.
    grid = GridND.line(-8.0, 8.0, 321, name="x")
    close = np.abs(fraunhofer(Slit(width=1.0).transmit(plane_wave(grid, K)), 0.1).values)
    assert close[np.abs(grid.x) > 1].max() < 0.1 * close.max()


def test_fraunhofer_needs_a_distance_beyond_l_squared_over_lambda():
    grid = GridND.line(-60.0, 60.0, 3001, name="x")
    behind = Slit(width=3.0).transmit(plane_wave(grid, K))  # L^2 / lambda = 9
    errors = []
    for distance in (9.0, 18.0, 90.0):
        # Compared near the axis, where the angles are small.
        near_axis = np.abs(grid.x) < distance / 6
        close, exact = (f(behind, distance).values[near_axis] for f in (fraunhofer, fresnel))
        errors.append(np.linalg.norm(close - exact) / np.linalg.norm(exact))
    assert errors[0] > 2 * errors[1] > 4 * errors[2]
    assert errors[2] < 0.1


def test_in_a_plane_fresnel_is_the_product_of_both_directions():
    line = GridND.line(-8.0, 8.0, 161, name="x")
    plane = GridND.uniform([(-8, 8), (-8, 8)], 161, names=["x", "y"])
    one = beam(1.5, line)
    both = Field(np.outer(one.values, one.values), plane, K)
    for method in (fresnel, fraunhofer):
        single = method(one, 6.0).values * np.exp(-1j * K * 6.0)
        together = method(both, 6.0).values * np.exp(-1j * K * 6.0)
        np.testing.assert_allclose(together, np.outer(single, single), atol=1e-6)


# -- slits -------------------------------------------------------------------


def test_opening_grows_smoothly_with_the_width():
    # Not by whole samples: a slider on the width must not jump.
    grid = GridND.line(-1.0, 1.0, 21, name="x")
    for width in (0.50, 0.53, 0.57):
        assert Slit(width).transmission(grid).sum() * grid.dx == pytest.approx(width)


def test_slits_add():
    pair = Slit(0.5, x0=-1.0) + Slit(0.5, x0=1.0)
    np.testing.assert_allclose(pair.transmission(SCREEN), Slits(2, 0.5, 2.0).transmission(SCREEN))


@pytest.mark.parametrize("bad", [lambda: Slit(0.0), lambda: Slits(0, 1.0, 2.0), lambda: Slits(2, 1.0, 0.5)])
def test_impossible_slits_are_refused(bad):
    with pytest.raises(ValueError):
        bad()
