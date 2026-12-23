# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import Currents, Field, dipole, magnetic_field, poynting, propagate
from eigora.grids import GridND

K = 2 * np.pi  # wavelength 1
RNG = np.random.default_rng(0)
# Seven elements of any size, phase and orientation, within half a wavelength.
ANYTHING = Currents(
    RNG.uniform(-0.25, 0.25, (7, 3)), RNG.normal(size=(7, 3)) + 1j * RNG.normal(size=(7, 3)), K
)


def sphere(n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Directions (3, n, 2n) and weights that integrate a smooth function over all of them."""
    cos, weights = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * np.pi / n
    sin = np.sqrt(1 - cos**2)
    directions = [np.outer(sin, np.cos(phi)), np.outer(sin, np.sin(phi)), np.outer(cos, np.ones(2 * n))]
    return np.stack(directions), np.outer(weights, np.full(2 * n, np.pi / n))


def in_the_plane(theta: np.ndarray) -> np.ndarray:
    """Directions at an angle theta from z, towards x."""
    return np.stack([np.sin(theta), 0 * theta, np.cos(theta)])


# -- exact field -------------------------------------------------------------


@pytest.mark.parametrize("distance", [0.5, 4.0])
def test_the_fields_obey_maxwell_equations(distance):
    h = 0.005
    offsets = np.arange(-1, 2) * h
    x, y, z = np.meshgrid(offsets + distance, offsets - 0.3, offsets + 0.2, indexing="ij")
    e, b = ANYTHING.fields_at(x, y, z)

    def d(v, axis):
        return np.gradient(v, h, axis=axis)[1, 1, 1]

    def curl(v):
        return np.array([d(v[2], 1) - d(v[1], 2), d(v[0], 2) - d(v[2], 0), d(v[1], 0) - d(v[0], 1)])

    size = np.abs(e).max() * K
    np.testing.assert_allclose(curl(e), 1j * K * b[:, 1, 1, 1], atol=2e-3 * size)
    np.testing.assert_allclose(curl(b), -1j * K * e[:, 1, 1, 1], atol=2e-3 * size)


@pytest.mark.parametrize("radius", [0.05, 1.0, 30.0])
def test_a_dipole_radiates_the_power_of_larmor_through_any_sphere(radius):
    moment = np.array([0.3, 0.4j, -1.2])
    directions, weights = sphere()
    e, b = dipole(moment, K).fields_at(*(radius * directions))
    flux = 0.5 * np.sum(np.cross(e, b.conj(), axis=0).real * directions, axis=0)
    expected = K**4 * np.sum(np.abs(moment) ** 2) / (12 * np.pi)
    assert np.sum(flux * weights) * radius**2 == pytest.approx(expected, rel=1e-6)


def test_no_axis_is_special():
    # Turning the currents turns the field with them.
    turn, _ = np.linalg.qr(RNG.normal(size=(3, 3)))
    turn *= np.linalg.det(turn)
    points = RNG.uniform(1, 2, (3, 10))
    turned = Currents(ANYTHING.positions @ turn.T, ANYTHING.elements @ turn.T, K)
    for before, after in zip(ANYTHING.fields_at(*points), turned.fields_at(*(turn @ points))):
        np.testing.assert_allclose(after, turn @ before, rtol=1e-10)


def test_after_a_plane_the_field_is_the_one_propagate_finds():
    # A sheet of current sends a beam both ways: directly, or by its values on the plane z = 0.
    sheet = GridND.cube(2.5, 26, ndim=2, names=["x", "y"])
    x, y = sheet.coordinates()
    density = Field(np.multiply.outer([1, 0.5j, 0], np.exp(-(x**2) - y**2)), sheet, K)
    beam = Currents.from_density(density)

    def at_distance(z):
        return Currents(beam.positions - (0, 0, z), beam.elements, K)

    plane = GridND.cube(6.0, 73, ndim=2, names=["x", "y"])
    start = at_distance(1.0).fields(plane)[0]
    after = at_distance(3.0).fields(plane)
    for found, exact in zip((propagate(start, 2.0), magnetic_field(start, 2.0)), after):
        assert np.abs(found.values - exact.values).max() < 3e-3 * np.abs(exact.values).max()


def test_on_a_grid_the_fields_can_be_animated_and_give_the_flux():
    grid = GridND.uniform([(1, 2), (-1, 1)], (5, 6), names=["x", "z"])
    electric, magnetic = ANYTHING.fields(grid)
    x, z = grid.coordinates()
    np.testing.assert_array_equal(electric.values, ANYTHING.fields_at(x, 0.0, z)[0])
    assert electric.omega == K
    assert poynting(electric, magnetic).shape == (3, 5, 6)


def test_the_field_is_not_defined_on_a_source():
    e, b = dipole((0, 0, 1), K).fields_at([0.0, 1.0], 0.0, 0.0)
    assert np.isnan(e[:, 0]).all() and np.isnan(b[:, 0]).all()
    assert np.isfinite(e[:, 1]).all() and np.isfinite(b[:, 1]).all()


# -- far field ---------------------------------------------------------------


def test_far_away_the_field_is_a_spherical_wave():
    directions, _ = sphere(6)
    amplitude = ANYTHING.far_field(directions)
    errors = []
    for r in (50.0, 500.0):
        e, b = ANYTHING.fields_at(*(r * directions))
        far = amplitude * np.exp(1j * K * r) / r
        errors.append(np.abs(e - far).max() / np.abs(far).max())
        assert np.abs(b - np.cross(directions, far, axis=0)).max() < 2 * errors[-1] * np.abs(far).max()
    assert errors[0] < 0.02
    assert errors[1] == pytest.approx(errors[0] / 10, rel=0.05)


def test_the_far_field_is_the_fourier_transform_of_the_currents():
    box = GridND.cube(1.0, 41, ndim=3)
    r_squared, size = sum(c**2 for c in box.coordinates()), 0.2
    density = Field(np.multiply.outer([0, 0, 1], np.exp(-r_squared / (2 * size**2)) + 0j), box, K)
    theta = np.linspace(0, np.pi, 7)
    transform = (2 * np.pi) ** 1.5 * size**3 * np.exp(-((K * size) ** 2) / 2)
    e_z = Currents.from_density(density).far_field(in_the_plane(theta))[2]
    np.testing.assert_allclose(e_z, 1j * K / (4 * np.pi) * transform * np.sin(theta) ** 2, atol=1e-5)


def test_a_half_wave_antenna_has_its_known_pattern():
    wire = GridND.line(-0.25, 0.25, 401, name="z")
    current = Field(np.multiply.outer([0, 0, 1], np.cos(K * wire.x) + 0j), wire, K)
    theta = np.linspace(0.05, np.pi - 0.05, 30)
    amplitude = np.linalg.norm(Currents.from_density(current).far_field(in_the_plane(theta)), axis=0)
    expected = np.cos(np.pi / 2 * np.cos(theta)) / np.sin(theta) / (2 * np.pi)
    np.testing.assert_allclose(amplitude, expected, rtol=1e-4)


def test_a_phase_step_steers_an_array():
    n, spacing, target = 12, 0.5, 0.4
    x = spacing * np.arange(n)
    positions = np.stack([x, 0 * x, 0 * x], axis=1)
    # The phases of the plane wave that leaves towards the target.
    phases = np.exp(1j * K * np.sin(target) * x)
    array = Currents(positions, np.multiply.outer(phases, [0, 1, 0]), K)
    theta = np.linspace(-np.pi / 2, np.pi / 2, 3601)
    amplitude = np.linalg.norm(array.far_field(in_the_plane(theta)), axis=0)
    one = np.linalg.norm(Currents([(0, 0, 0)], [(0, 1, 0)], K).far_field((0, 0, 1)))
    assert theta[amplitude.argmax()] == pytest.approx(target, abs=1e-3)
    # Read at the target itself, which falls between two samples of theta.
    assert np.linalg.norm(array.far_field(in_the_plane(np.array(target)))) == pytest.approx(n * one)


# -- dipole approximation ----------------------------------------------------


def wire(length: float, centre: tuple = (0, 0, 0)) -> Currents:
    z = (np.arange(200) + 0.5) * length / 200 - length / 2
    return Currents(np.stack([0 * z, 0 * z, z], axis=1) + centre, np.tile([0, 0, length / 200], (200, 1)), K)


def dipole_error(source: Currents) -> float:
    directions, _ = sphere(8)
    exact = source.far_field(directions)
    return np.linalg.norm(source.dipole_approximation().far_field(directions) - exact) / np.linalg.norm(exact)


def test_the_dipole_approximation_needs_a_source_smaller_than_the_wavelength():
    # What is neglected grows as (L / wavelength)^2.
    assert dipole_error(wire(0.1)) < 0.01
    assert dipole_error(wire(0.1)) == pytest.approx(4 * dipole_error(wire(0.05)), rel=0.02)
    assert dipole_error(wire(3.0)) > 1


def test_the_dipole_sits_at_the_centre_of_the_source():
    assert dipole_error(wire(0.1, centre=(5.0, -2.0, 1.0))) == pytest.approx(dipole_error(wire(0.1)), rel=0.05)


def test_a_dipole_is_its_own_approximation():
    moment = np.array([0.3, 0.4j, -1.2])
    p = dipole(moment, K, (1, 2, 3))
    np.testing.assert_allclose(p.dipole_approximation().elements, p.elements)
    np.testing.assert_allclose(p.dipole_approximation().positions, p.positions)
    # Its far field is omega^2 / 4 pi times the part of p perpendicular to the direction.
    np.testing.assert_allclose(dipole(moment, K).far_field((0, 0, 1)), K**2 / (4 * np.pi) * np.array([0.3, 0.4j, 0]))


def test_a_closed_loop_has_no_electric_dipole():
    phi = np.arange(40) * np.pi / 20
    ring = np.stack([np.cos(phi), np.sin(phi), 0 * phi], axis=1)
    loop = Currents(0.05 * ring, np.stack([-np.sin(phi), np.cos(phi), 0 * phi], axis=1), K)
    np.testing.assert_allclose(loop.dipole_approximation().elements, 0, atol=1e-12)


# -- building ----------------------------------------------------------------


def test_currents_add():
    first, second = Currents([(0, 0, 0)], [(1, 0, 0)], K), Currents([(0, 1, 0)], [(0, 0, 2j)], K)
    points = (2.0, 0.3, -1.0)
    separate = first.fields_at(*points)[0] + second.fields_at(*points)[0]
    np.testing.assert_allclose((first + second).fields_at(*points)[0], separate)
    with pytest.raises(ValueError, match="frequency"):
        first + Currents([(0, 0, 0)], [(1, 0, 0)], 2 * K)


@pytest.mark.parametrize("positions, elements", [([(0, 0)], [(1, 0)]), ([(0, 0, 0)], [(1, 0, 0), (0, 1, 0)])])
def test_each_position_needs_one_vector(positions, elements):
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        Currents(positions, elements, K)


def test_a_density_is_a_vector():
    with pytest.raises(ValueError, match="components"):
        Currents.from_density(Field(np.ones(5, complex), GridND.line(0, 1, 5, name="z"), K))


def test_directions_must_be_unit_vectors():
    with pytest.raises(ValueError, match="length 1"):
        ANYTHING.far_field((1, 0, 1))


# -- vector potential --------------------------------------------------------


@pytest.mark.parametrize("distance", [0.5, 4.0])
def test_both_fields_come_from_the_vector_potential(distance):
    h = 0.005
    r = np.meshgrid(*[np.arange(-2, 3) * h + c for c in (distance, -0.3, 0.2)], indexing="ij")
    e, b = ANYTHING.fields_at(*r)
    a = ANYTHING.potential_at(*r)

    def d(v, axis):
        return np.gradient(v, h, axis=axis)

    curl = np.array([d(a[2], 1) - d(a[1], 2), d(a[0], 2) - d(a[2], 0), d(a[1], 0) - d(a[0], 1)])
    # The charges of the source give V, from div A = i omega V.
    v = sum(d(a[i], i) for i in range(3)) / (1j * K)
    changing = 1j * K * a - np.array([d(v, i) for i in range(3)])

    centre = (slice(None), 2, 2, 2)
    size = np.abs(e).max()
    np.testing.assert_allclose(curl[centre], b[centre], atol=5e-3 * size)
    np.testing.assert_allclose(changing[centre], e[centre], atol=5e-3 * size)


def test_the_potential_on_a_grid_is_the_one_at_its_points():
    plane = GridND.uniform([(1, 2), (-1, 1)], 5, names=["x", "z"])
    x, z = plane.coordinates()
    on_grid = ANYTHING.potential(plane)
    np.testing.assert_allclose(on_grid.values, ANYTHING.potential_at(x, 0, z))
    assert (on_grid.grid, on_grid.omega) == (plane, K)
