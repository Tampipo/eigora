# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import Field, Lens, OpticalBench, Slit, Slits, Stop, fresnel, plane_wave
from eigora.functions import gaussian
from eigora.grids import Axis, GridND

K = 2 * np.pi  # wavelength 1
SCREEN = GridND.line(-300.0, 300.0, 3001, name="x")
X = SCREEN.x

# Object at z = 0, its image through the first lens is the object of the second.
TWO_LENSES = OpticalBench([(750.0, Lens(500.0)), (3000.0, Lens(500.0))])


# -- rays --------------------------------------------------------------------


@pytest.mark.parametrize("distance", [600.0, 750.0, 2000.0])
def test_one_lens_follows_the_thin_lens_formula(distance):
    focal = 500.0
    image = OpticalBench([(distance, Lens(focal))]).image()
    after_lens = image.position - distance
    assert 1 / after_lens + 1 / distance == pytest.approx(1 / focal)
    assert image.magnification == pytest.approx(-after_lens / distance)


def test_a_magnifying_glass_gives_a_virtual_image_upright_and_larger():
    image = OpticalBench([(30.0, Lens(50.0))]).image()
    assert image.position == pytest.approx(30.0 - 75.0)
    assert image.magnification == pytest.approx(2.5)


def test_an_object_in_the_focal_plane_has_its_image_at_infinity():
    assert np.isinf(OpticalBench([(50.0, Lens(50.0))]).image().position)


def test_all_rays_from_a_point_meet_again_at_its_image():
    image = TWO_LENSES.image()
    slopes = np.linspace(-0.02, 0.02, 7)
    heights = TWO_LENSES.trace(10.0, slopes, image.position)
    np.testing.assert_allclose(heights, 10.0 * image.magnification)


def test_rays_are_straight_between_the_elements_and_bend_at_a_lens():
    bench = OpticalBench([(50.0, Slit(3.0)), (100.0, Lens(100.0))])
    z = np.array([0.0, 50.0, 100.0, 150.0, 200.0])
    # A ray parallel to the axis goes to the focus, 100 after the lens.
    np.testing.assert_allclose(bench.trace(4.0, 0.0, z), [4.0, 4.0, 4.0, 2.0, 0.0], atol=1e-12)


# -- waves -------------------------------------------------------------------


@pytest.mark.parametrize("bench", [OpticalBench([(750.0, Lens(500.0))]), TWO_LENSES])
def test_waves_form_the_image_where_the_rays_meet(bench):
    # Three smooth spots of different sizes, which a lens of finite size can
    # reproduce fully, unlike sharp edges. Not symmetric, to see the image turn.
    spots = ((-20.0, 2.0), (2.0, 4.0), (25.0, 6.0))
    wave = Field(sum(gaussian(X, x0, sigma) for x0, sigma in spots) + 0j, SCREEN, K)
    image = bench.image()
    found = bench.propagate(wave, image.position).intensity()
    m = image.magnification
    expected = 0.5 * sum(gaussian(X / m, x0, sigma) for x0, sigma in spots) ** 2 / abs(m)
    assert np.abs(found - expected).max() < 1e-3 * expected.max()


def test_the_picture_is_blurred_away_from_the_image():
    bench = OpticalBench([(750.0, Lens(500.0))])
    wave = Slits(2, 6.0, 20.0).transmit(plane_wave(SCREEN, K))

    def contrast(z):
        intensity = bench.propagate(wave, z).intensity()
        return np.interp(0.0, X, intensity) / intensity.max()

    assert contrast(bench.image().position) < 0.01 < 0.1 < contrast(1500.0)


def test_a_small_stop_in_the_fourier_plane_erases_the_pattern_of_a_grating():
    # 4f: lens, Fourier plane, lens, each f apart. Orders of the grating sit at
    # multiples of f / period = 50 in the Fourier plane.
    f, period = 500.0, 10.0
    grating = Slits(25, period / 2, period).transmit(plane_wave(SCREEN, K))
    centre = np.abs(X) < 2 * period

    def ripple(diameter):
        bench = OpticalBench([(f, Lens(f)), (2 * f, Stop(diameter)), (3 * f, Lens(f))])
        assert bench.image().position == pytest.approx(4 * f)
        assert bench.image().magnification == pytest.approx(-1)
        seen = bench.propagate(grating, 4 * f).intensity()[centre]
        return seen.std() / seen.mean()

    assert ripple(60.0) < 0.05
    assert ripple(140.0) > 0.7


def test_an_axis_of_distances_gives_the_map_along_the_bench():
    bench = OpticalBench([(750.0, Lens(500.0)), (1000.0, Stop(40.0))])
    wave = Slit(20.0).transmit(plane_wave(SCREEN, K))
    along = bench.propagate(wave, Axis(0.0, 2000.0, 5, name="z"))
    assert along.grid.names == ("x", "z")
    np.testing.assert_allclose(along.values[:, 1], fresnel(wave, 500.0).values)
    np.testing.assert_allclose(along.values[:, 3], bench.propagate(wave, 1500.0).values)
    # On an element, the wave is the one just behind it.
    assert np.abs(along.values[np.abs(X) > 21, 2]).max() < 1e-12


# -- layout ------------------------------------------------------------------


@pytest.mark.parametrize("positions", [(100.0, 50.0), (-1.0, 50.0)])
def test_elements_are_given_in_the_order_light_meets_them(positions):
    with pytest.raises(ValueError, match="order"):
        OpticalBench([(z, Lens(10.0)) for z in positions])


def test_light_is_only_followed_forwards():
    wave = Slit(20.0).transmit(plane_wave(SCREEN, K))
    with pytest.raises(ValueError, match="distance"):
        TWO_LENSES.propagate(wave, -1.0)
    with pytest.raises(ValueError, match="distance"):
        TWO_LENSES.trace(0.0, 0.1, -1.0)
