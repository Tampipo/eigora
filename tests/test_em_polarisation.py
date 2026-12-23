# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import LEFT, RIGHT, plane_wave
from eigora.grids import GridND

OMEGA = 2 * np.pi
BOX = GridND.cube(0.1, 21, ndim=3, names=["x", "y", "z"])
ANGLE, AZIMUTH = 0.6, 1.1
DIRECTION = np.array(
    [np.sin(ANGLE) * np.cos(AZIMUTH), np.sin(ANGLE) * np.sin(AZIMUTH), np.cos(ANGLE)]
)
ELLIPTIC = (0.8, 0.3 - 0.5j)


# -- one wave ----------------------------------------------------------------


def test_a_wave_advances_along_its_direction():
    along = sum(u * r for u, r in zip(DIRECTION, BOX.coordinates()))
    wave = plane_wave(BOX, OMEGA, ANGLE, AZIMUTH)
    np.testing.assert_allclose(wave.values, np.exp(1j * OMEGA * along))


def test_the_electric_field_is_perpendicular_to_the_direction():
    field = plane_wave(BOX, OMEGA, ANGLE, AZIMUTH, ELLIPTIC)
    np.testing.assert_allclose(np.tensordot(DIRECTION, field.values, axes=1), 0, atol=1e-14)


def test_the_two_amplitudes_share_the_intensity():
    field = plane_wave(BOX, OMEGA, ANGLE, AZIMUTH, ELLIPTIC)
    np.testing.assert_allclose(field.intensity(), 0.5 * (0.8**2 + 0.3**2 + 0.5**2))


@pytest.mark.parametrize(
    "polarisation, turn", [((0.6, 0.8), 0.0), (LEFT, 0.5), (RIGHT, -0.5)], ids=["linear", "left", "right"]
)
def test_left_turns_counterclockwise_for_who_receives_the_light(polarisation, turn):
    # Light comes towards the observer, so counterclockwise is positive around its direction.
    field = plane_wave(BOX, OMEGA, ANGLE, AZIMUTH, polarisation)
    now, later = field.at(0.0), field.at(field.period / 4)
    turned = np.tensordot(DIRECTION, np.cross(now, later, axis=0), axes=1)
    np.testing.assert_allclose(turned, turn, atol=1e-12)


@pytest.mark.parametrize("polarisation", [LEFT, RIGHT])
def test_a_circular_field_keeps_its_length(polarisation):
    field = plane_wave(BOX, OMEGA, ANGLE, AZIMUTH, polarisation)
    np.testing.assert_allclose(np.sum(field.at(0.17) ** 2, axis=0), 0.5)


# -- sums of waves -----------------------------------------------------------


def test_a_sum_of_waves_obeys_maxwell_equations():
    waves = [(0.0, 0.0, LEFT), (ANGLE, AZIMUTH, ELLIPTIC), (1.2, -2.0, (0.4j, 1.0))]
    electric = [plane_wave(BOX, OMEGA, *wave) for wave in waves]
    magnetic = [plane_wave(BOX, OMEGA, angle, azimuth, (-b, a)) for angle, azimuth, (a, b) in waves]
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
    linear = plane_wave(BOX, OMEGA, polarisation=(np.sqrt(2), 0))
    np.testing.assert_allclose(total.values, linear.values, atol=1e-14)


@pytest.mark.parametrize("polarisation, contrast", [((0, 1), 1.0), ((1, 0), 0.0)])
def test_perpendicular_fields_make_no_fringes(polarisation, contrast):
    # Two waves at right angles: their fields are parallel along y, perpendicular in the plane.
    screen = GridND.line(-1.0, 1.0, 2001, name="x")
    pair = [plane_wave(screen, OMEGA, angle, polarisation=polarisation) for angle in (np.pi / 4, -np.pi / 4)]
    intensity = (pair[0] + pair[1]).intensity()
    measured = (intensity.max() - intensity.min()) / (intensity.max() + intensity.min())
    assert measured == pytest.approx(contrast, abs=1e-4)


def test_a_scalar_wave_does_not_add_to_a_polarised_one():
    with pytest.raises(ValueError, match="polarised"):
        plane_wave(BOX, OMEGA) + plane_wave(BOX, OMEGA, polarisation=LEFT)
