# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import plane_wave
from eigora.grids import GridND

OMEGA = 2 * np.pi
BOX = GridND.cube(0.1, 21, ndim=3, names=["x", "y", "z"])
DIRECTION = np.array([0.36, 0.48, 0.8])
# Two unit vectors perpendicular to it, such that FIRST x SECOND = DIRECTION.
FIRST, SECOND = np.array([0.48, 0.64, -0.6]), np.array([-0.8, 0.6, 0.0])
# Of a wave along z.
LEFT, RIGHT = np.array([1, 1j, 0]) / np.sqrt(2), np.array([1, -1j, 0]) / np.sqrt(2)
ELLIPTIC = 0.8 * FIRST + (0.3 - 0.5j) * SECOND


# -- one wave ----------------------------------------------------------------


def test_a_wave_advances_along_its_direction():
    along = sum(u * r for u, r in zip(DIRECTION, BOX.coordinates()))
    wave = plane_wave(BOX, OMEGA, DIRECTION)
    np.testing.assert_allclose(wave.values, np.exp(1j * OMEGA * along))


def test_the_polarisation_is_the_electric_field_at_the_origin():
    centre = plane_wave(BOX, OMEGA, DIRECTION, ELLIPTIC).values[:, 10, 10, 10]
    np.testing.assert_allclose(centre, ELLIPTIC, atol=1e-12)


@pytest.mark.parametrize("direction", [(0, 0, 1), DIRECTION, (0.6, 0, -0.8)])
def test_the_electric_field_must_be_perpendicular_to_the_direction(direction):
    with pytest.raises(ValueError, match="perpendicular"):
        plane_wave(BOX, OMEGA, direction, (0.1, 1, 1))


@pytest.mark.parametrize("direction", [(1, 0, 1), (0, 0, 0)])
def test_the_direction_must_be_a_unit_vector(direction):
    # Otherwise direction x E would silently give a wrong magnetic field.
    with pytest.raises(ValueError, match="length 1"):
        plane_wave(BOX, OMEGA, direction)


@pytest.mark.parametrize(
    "direction, polarisation, turn",
    [
        ((0, 0, 1), (0.6, 0.8, 0), 0.0),
        ((0, 0, 1), LEFT, 0.5),
        ((0, 0, 1), RIGHT, -0.5),
        (DIRECTION, (FIRST + 1j * SECOND) / np.sqrt(2), 0.5),
    ],
    ids=["linear", "left", "right", "left tilted"],
)
def test_left_turns_counterclockwise_for_who_receives_the_light(direction, polarisation, turn):
    # Light comes towards the observer, so counterclockwise is positive around its direction.
    field = plane_wave(BOX, OMEGA, direction, polarisation)
    now, later = field.at(0.0), field.at(field.period / 4)
    turned = np.tensordot(direction, np.cross(now, later, axis=0), axes=1)
    np.testing.assert_allclose(turned, turn, atol=1e-12)


@pytest.mark.parametrize("polarisation", [LEFT, RIGHT])
def test_a_circular_field_keeps_its_length(polarisation):
    field = plane_wave(BOX, OMEGA, polarisation=polarisation)
    np.testing.assert_allclose(np.sum(field.at(0.17) ** 2, axis=0), 0.5)


# -- sums of waves -----------------------------------------------------------


def test_a_sum_of_waves_obeys_maxwell_equations():
    # The last one goes backwards.
    waves = [((0, 0, 1), LEFT), (DIRECTION, ELLIPTIC), ((-0.6, 0, -0.8), (0.8j, 1, -0.6j))]
    electric = [plane_wave(BOX, OMEGA, u, e) for u, e in waves]
    magnetic = [plane_wave(BOX, OMEGA, u, np.cross(u, e)) for u, e in waves]
    e = sum(electric[1:], electric[0]).values
    b = sum(magnetic[1:], magnetic[0]).values

    # Central differences, at the points that have two neighbours along each axis.
    inside = (slice(1, -1),) * 3

    def d(values, axis):
        return np.gradient(values, BOX.spacing[axis], axis=axis)[inside]

    def curl(v):
        return np.stack([d(v[2], 1) - d(v[1], 2), d(v[0], 2) - d(v[2], 0), d(v[1], 0) - d(v[0], 1)])

    np.testing.assert_allclose(sum(d(e[i], i) for i in range(3)), 0, atol=1e-2)
    np.testing.assert_allclose(sum(d(b[i], i) for i in range(3)), 0, atol=1e-2)
    np.testing.assert_allclose(curl(e), 1j * OMEGA * b[:, *inside], atol=1e-2)
    np.testing.assert_allclose(curl(b), -1j * OMEGA * e[:, *inside], atol=1e-2)


def test_left_and_right_add_up_to_a_linear_wave():
    total = plane_wave(BOX, OMEGA, polarisation=LEFT) + plane_wave(BOX, OMEGA, polarisation=RIGHT)
    linear = plane_wave(BOX, OMEGA, polarisation=(np.sqrt(2), 0, 0))
    np.testing.assert_allclose(total.values, linear.values, atol=1e-14)


@pytest.mark.parametrize(
    "fields, contrast", [([(0, 1, 0), (0, 1, 0)], 1.0), ([(1, 0, -1), (1, 0, 1)], 0.0)], ids=["parallel", "perpendicular"]
)
def test_perpendicular_fields_make_no_fringes(fields, contrast):
    # Two waves at right angles to each other.
    directions = np.array([(1, 0, 1), (-1, 0, 1)]) / np.sqrt(2)
    screen = GridND.line(-1.0, 1.0, 2001, name="x")
    pair = [plane_wave(screen, OMEGA, u, e) for u, e in zip(directions, fields)]
    intensity = (pair[0] + pair[1]).intensity()
    measured = (intensity.max() - intensity.min()) / (intensity.max() + intensity.min())
    assert measured == pytest.approx(contrast, abs=1e-4)


def test_a_scalar_wave_does_not_add_to_a_polarised_one():
    with pytest.raises(ValueError, match="polarised"):
        plane_wave(BOX, OMEGA) + plane_wave(BOX, OMEGA, polarisation=LEFT)
