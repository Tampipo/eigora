# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import Field, Lens, Slit, Slits, Stop, angular_spectrum, fresnel, plane_wave
from eigora.functions import gaussian
from eigora.grids import GridND

K = 2 * np.pi  # wavelength 1
FOCAL = 400.0
SCREEN = GridND.line(-150.0, 150.0, 1501, name="x")
X = SCREEN.x


# -- stop --------------------------------------------------------------------


def test_on_a_line_a_stop_is_a_slit():
    np.testing.assert_allclose(Stop(7.3).transmission(SCREEN), Slit(7.3).transmission(SCREEN))


def test_in_a_plane_a_stop_is_a_disc():
    plane = GridND.cube(3.0, 121, ndim=2, names=["x", "y"])
    area = Stop(4.0).transmission(plane).sum() * plane.volume_element
    assert area == pytest.approx(np.pi * 2.0**2, rel=1e-3)


# -- lens --------------------------------------------------------------------


@pytest.mark.parametrize("opening", [Slit(12.0, x0=5.0), Slits(3, 6.0, 15.0)])
def test_a_lens_takes_the_fourier_transform_from_one_focal_plane_to_the_other(opening):
    # Wide enough for the lens to catch almost everything the slits send.
    grid = GridND.line(-300.0, 300.0, 3001, name="x")
    start = opening.transmit(plane_wave(grid, K))
    found = fresnel(Lens(FOCAL).transmit(fresnel(start, FOCAL)), FOCAL).values
    expected = angular_spectrum(start, K * grid.x / FOCAL) * np.exp(2j * K * FOCAL) / np.sqrt(1j * FOCAL)
    centre = np.abs(grid.x) < 100
    assert np.abs(found - expected)[centre].max() < 1e-3 * np.abs(expected).max()


def test_a_tilted_wave_is_focused_off_the_axis():
    tilted = Slit(100.0).transmit(plane_wave(SCREEN, K, (0.1, 0, np.sqrt(0.99))))
    focus = fresnel(Lens(FOCAL).transmit(tilted), FOCAL).intensity()
    assert X[focus.argmax()] == pytest.approx(0.1 * FOCAL, abs=SCREEN.dx)


def test_the_diameter_of_the_lens_sets_the_size_of_the_focus():
    # A slit of width D sends nothing at sin(theta) = 1 / D, that is at x = f / D.
    focused = fresnel(Lens(FOCAL, diameter=80.0).transmit(plane_wave(SCREEN, K)), FOCAL)
    intensity = np.interp([0.0, FOCAL / 80.0], X, focused.intensity())
    assert intensity[1] < 1e-3 * intensity[0]


def test_a_diverging_lens_spreads_the_beam_as_if_it_came_from_its_focus():
    beam = Field(gaussian(X, sigma=20.0).astype(complex), SCREEN, K)
    intensity = fresnel(Lens(-FOCAL).transmit(beam), 200.0).intensity()
    width = np.sqrt(np.sum(X**2 * intensity) / np.sum(intensity))
    # Spreading by diffraction, 0.08 here, adds in quadrature to the geometric 1.5.
    spread = 200.0 / (2 * K * (20.0 / np.sqrt(2)) ** 2)
    assert width == pytest.approx(20.0 / np.sqrt(2) * np.hypot(1.5, spread), rel=1e-4)


def test_a_lens_the_grid_cannot_follow_is_refused():
    # Far from the axis the phase turns by more than pi from one sample to the next.
    coarse = GridND.line(-150.0, 150.0, 301, name="x")
    with pytest.raises(ValueError, match="samples"):
        Lens(50.0).transmit(plane_wave(coarse, K))
    Lens(50.0, diameter=40.0).transmit(plane_wave(coarse, K))


@pytest.mark.parametrize("bad", [lambda: Lens(0.0), lambda: Lens(10.0, diameter=0.0), lambda: Stop(-1.0)])
def test_impossible_elements_are_refused(bad):
    with pytest.raises(ValueError):
        bad()
