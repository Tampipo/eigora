# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import Currents, bound_electron, scatter, structure_factor
from eigora.grids import GridND

K = 2 * np.pi  # wavelength 1
INCOMING = np.array([0.6, 0.0, 0.8])
ALONG_Y = (0, 1, 0)


def cross_section(wave: Currents) -> float:
    """Total, for one scatterer at the origin lit along x with E along z: symmetric around z."""
    cos, weights = np.polynomial.legendre.leggauss(12)
    directions = np.stack([np.sqrt(1 - cos**2), 0 * cos, cos])
    return 2 * np.pi * np.sum(np.sum(np.abs(wave.far_field(directions)) ** 2, axis=0) * weights)


# -- one scatterer -----------------------------------------------------------


def test_a_scatterer_sends_the_wave_of_its_induced_dipole():
    alpha, position = 0.02 + 0.01j, np.array([0.3, -1.2, 0.7])
    polarisation = np.array([0.8, 0.5j, -0.6])
    wave = scatter([position], alpha, K, INCOMING, polarisation)
    direction = np.array([0.48, 0.64, 0.6])
    phase = np.exp(-1j * K * (direction - INCOMING) @ position)
    across = polarisation - direction * (direction @ polarisation)
    np.testing.assert_allclose(wave.far_field(direction), K**2 * alpha / (4 * np.pi) * phase * across)


def test_the_cross_section_follows_the_polarisability():
    alpha = 0.02 + 0.01j
    wave = scatter([(0, 0, 0)], alpha, K, (1, 0, 0), (0, 0, 1))
    assert cross_section(wave) == pytest.approx(K**4 * abs(alpha) ** 2 / (6 * np.pi))


# -- bound electron ----------------------------------------------------------


def electron_cross_section(omega: float, **electron: float) -> float:
    return cross_section(scatter([(0, 0, 0)], bound_electron(omega, **electron), omega, (1, 0, 0), (0, 0, 1)))


@pytest.mark.parametrize("omega", [0.5, 3.0])
def test_a_free_electron_scatters_all_frequencies_alike(omega):
    # Thomson.
    assert electron_cross_section(omega, resonance=0, strength=0.1) == pytest.approx(0.1**2 / (6 * np.pi))


def test_far_below_resonance_blue_is_scattered_sixteen_times_more_than_red():
    # Rayleigh: omega^4, here from omega to 2 omega.
    red, blue = (electron_cross_section(omega, resonance=100.0) for omega in (0.5, 1.0))
    assert blue / red == pytest.approx(16, rel=1e-3)


def test_at_resonance_only_damping_limits_the_scattering():
    free = electron_cross_section(5.0, resonance=0, strength=1e-3)
    held = electron_cross_section(5.0, resonance=5.0, damping=0.01, strength=1e-3)
    assert held == pytest.approx(free * (5.0 / 0.01) ** 2)


# -- many scatterers ---------------------------------------------------------


def test_straight_ahead_all_the_scatterers_are_in_phase():
    positions = np.random.default_rng(1).uniform(-5, 5, (50, 3))
    many, one = scatter(positions, 0.01, K, INCOMING, ALONG_Y), scatter([(0, 0, 0)], 0.01, K, INCOMING, ALONG_Y)
    np.testing.assert_allclose(many.far_field(INCOMING), 50 * one.far_field(INCOMING))


def test_a_crystal_diffracts_where_bragg_says():
    # Planes 1.25 apart along x reflect the wave when 2 a sin(angle) = wavelength.
    spacing, n = 1.25, 6
    cell = GridND.cube(spacing * (n - 1) / 2, n)
    crystal = np.stack([c.ravel() for c in cell.coordinates()], axis=1)
    bragg = np.arcsin(1 / (2 * spacing))

    def reflected(angle):
        """Amplitude sent like a mirror, for light at an angle from the planes x = constant."""
        wave = scatter(crystal, 0.01, K, (-np.sin(angle), 0, np.cos(angle)), ALONG_Y)
        return np.linalg.norm(wave.far_field((np.sin(angle), 0, np.cos(angle))))

    one = 0.01 * K**2 / (4 * np.pi)
    assert reflected(bragg) == pytest.approx(n**3 * one)
    for angle in (0.3, 0.5, 0.7):
        # Elsewhere, the interference of n planes.
        half_phase = K * spacing * np.sin(angle)
        planes = abs(np.sin(n * half_phase) / np.sin(half_phase))
        assert reflected(angle) == pytest.approx(n**2 * planes * one)


def test_the_structure_factor_gives_the_far_field_of_any_arrangement():
    positions = np.random.default_rng(2).uniform(-2, 2, (9, 3))
    weights = np.arange(1, 10)
    wave = scatter(positions, 0.01 * weights, K, INCOMING, ALONG_Y)
    theta = np.linspace(-3, 3, 7)
    directions = np.stack([np.sin(theta), 0 * theta, np.cos(theta)])
    q = K * (directions - INCOMING[:, None])
    expected = 0.01 * K**2 / (4 * np.pi) * structure_factor(q, positions, weights)
    np.testing.assert_allclose(wave.far_field(directions)[1], expected)


def test_an_atom_at_the_centre_of_the_cell_puts_out_every_other_spot():
    a, n = 1.3, 4
    corners = np.stack([c.ravel() for c in GridND.cube(a * (n - 1) / 2, n).coordinates()], axis=1)
    centred = np.concatenate([corners, corners + a / 2])
    spots = 2 * np.pi / a * np.array([(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0)]).T
    np.testing.assert_allclose(np.abs(structure_factor(spots, corners)), n**3)
    np.testing.assert_allclose(np.abs(structure_factor(spots, centred)), [0, 2 * n**3, 0, 2 * n**3], atol=1e-9)


def test_each_scatterer_may_have_its_own_polarisability():
    positions = [(0, 0, 0), (0.2, 0.1, 0.4)]
    both = scatter(positions, [0.01, 0.03j], K, INCOMING, ALONG_Y)
    apart = [scatter([r], a, K, INCOMING, ALONG_Y) for r, a in zip(positions, [0.01, 0.03j])]
    np.testing.assert_allclose(both.elements, (apart[0] + apart[1]).elements)


def test_the_incoming_wave_must_be_transverse():
    with pytest.raises(ValueError, match="perpendicular"):
        scatter([(0, 0, 0)], 0.01, K, (0, 0, 1), (0, 0, 1))
