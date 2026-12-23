# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import OpticalBench, Polariser, Slit, WavePlate, plane_wave
from eigora.grids import GridND

OMEGA = 2 * np.pi
SCREEN = GridND.line(-5.0, 5.0, 101, name="x")
LEFT, RIGHT = np.array([1, 1j, 0]) / np.sqrt(2), np.array([1, -1j, 0]) / np.sqrt(2)
ELLIPTIC = np.array([0.8, 0.3 - 0.5j, 0])
QUARTER, HALF = np.pi / 2, np.pi


def linear(degrees):
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0])


def through(polarisation, *elements):
    """The electric field behind elements lit along z."""
    field = plane_wave(SCREEN, OMEGA, polarisation=polarisation)
    for element in elements:
        field = element.transmit(field)
    return field.values[:, 0]


def assert_same_polarisation(field, expected):
    # Up to a phase, which only shifts the origin of time.
    overlap = abs(np.vdot(expected, field))
    np.testing.assert_allclose(overlap, np.linalg.norm(field) * np.linalg.norm(expected))
    np.testing.assert_allclose(np.linalg.norm(field), np.linalg.norm(expected))


@pytest.mark.parametrize("degrees", [0, 30, 45, 90, 120])
def test_a_polariser_keeps_the_part_along_its_axis(degrees):
    behind = through(linear(0), Polariser(np.radians(degrees)))
    np.testing.assert_allclose(
        behind, np.cos(np.radians(degrees)) * linear(degrees), atol=1e-12
    )


def test_a_third_polariser_lets_light_through_two_crossed_ones():
    crossed = through(linear(0), Polariser(np.pi / 2))
    helped = through(linear(0), Polariser(np.pi / 4), Polariser(np.pi / 2))
    np.testing.assert_allclose(np.linalg.norm(crossed), 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(helped) ** 2, 0.25)


@pytest.mark.parametrize("degrees, expected", [(-45, LEFT), (45, RIGHT), (0, linear(0))])
def test_a_quarter_wave_plate_makes_circular_light(degrees, expected):
    assert_same_polarisation(through(linear(0), WavePlate(QUARTER, np.radians(degrees))), expected)


def test_a_half_wave_plate_mirrors_the_polarisation_about_its_axis():
    plate = WavePlate(HALF, np.radians(20))
    assert_same_polarisation(through(linear(0), plate), linear(40))
    assert_same_polarisation(through(LEFT, plate), RIGHT)


def test_plates_lose_no_light_and_their_delays_add_up():
    twice = through(ELLIPTIC, WavePlate(0.4, 0.3), WavePlate(0.7, 0.3))
    np.testing.assert_allclose(np.linalg.norm(twice), np.linalg.norm(ELLIPTIC))
    np.testing.assert_allclose(twice, through(ELLIPTIC, WavePlate(1.1, 0.3)))


def test_they_stand_on_an_optical_bench():
    lit = Slit(4.0).transmit(plane_wave(SCREEN, OMEGA, polarisation=linear(0)))
    # A plate without delay does nothing, but stops the wave at the same places.
    nothing = WavePlate(0.0, 0.0)
    free = OpticalBench([(1.0, nothing), (2.0, nothing)]).propagate(lit, 3.0).intensity()
    bench = OpticalBench([(1.0, WavePlate(HALF, np.pi / 8)), (2.0, Polariser(0.0))])
    np.testing.assert_allclose(bench.propagate(lit, 3.0).intensity(), free / 2, atol=1e-12)


@pytest.mark.parametrize("element", [Polariser(0.0), WavePlate(QUARTER, 0.0)])
def test_a_scalar_wave_has_no_polarisation_to_change(element):
    with pytest.raises(ValueError, match="polarisation"):
        element.transmit(plane_wave(SCREEN, OMEGA))
