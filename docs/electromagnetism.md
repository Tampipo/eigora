# Electromagnetism

Waves at a single frequency. The state is a complex amplitude **E**(r), and the physical field is Re[**E**(r) e^{−iωt}]: one array holds the whole motion, so there is nothing to step in time.

> **Units:** c = ε₀ = µ₀ = 1. The vacuum wavenumber and ω are the same number, and `omega = 2 * np.pi` makes the wavelength 1.

---

## Quick start

A plane wave through a slit, and everything behind it.

```python
import numpy as np
from eigora.em import Slit, plane_wave, propagate
from eigora.grids import Axis, GridND

omega = 2 * np.pi                                      # wavelength = 1
screen = GridND.line(-15.0, 15.0, 1001, name="x")      # the plane z = 0

behind = Slit(width=4.0).transmit(plane_wave(screen, omega))
wave = propagate(behind, Axis(0.0, 40.0, 300, name="z"))

wave.grid.names        # ('x', 'z')
wave.at(0.25)          # the real field at t = 0.25
wave.intensity()       # time average of its square
```

A grid's axis names say which coordinates it covers. Any of x, y, z it leaves out is held at 0.

---

## Plane waves and polarisation

A plane wave travels along a unit vector **u**, z by default. Light is a vector wave: **E** and **B** are perpendicular to **u** and to each other, with **B** = **u** × **E**. Give `plane_wave` a polarisation, the complex vector **E** at the origin, and its values gain a first axis for the x, y and z components.

```python
u, e = (0.6, 0, 0.8), (0.8, 1j, -0.6)                    # e must be perpendicular to u
line = GridND.line(0.0, 3.0, 301, name="z")

electric = plane_wave(line, omega, u, e)
magnetic = plane_wave(line, omega, u, np.cross(u, e))

electric.values.shape                                    # (3, 301)
np.linalg.norm(electric.at(0.1), axis=0)                 # 1.0 everywhere: E turns, its length stays
```

| Polarisation | Components of **e** along two perpendicular unit vectors |
|---|---|
| Linear | same phase, up to a sign: `(1, 0, 0)`, `(0.6, 0.8, 0)` |
| Circular | same size, a quarter turn apart. Along z: `(1, 1j, 0)` is left, `(1, -1j, 0)` is right |
| Elliptic | anything else |

Left means counterclockwise for the observer who receives the light. For another direction, take two unit vectors with **e**₁ × **e**₂ = **u**: left is **e**₁ + i**e**₂, right is **e**₁ − i**e**₂.

Waves add with `+`, and their fields interfere only as far as they are parallel. Two waves crossing at a right angle:

```python
s = np.sqrt(0.5)

def crossed(e1, e2):
    return (plane_wave(screen, omega, (s, 0, s), e1) + plane_wave(screen, omega, (-s, 0, s), e2)).intensity()

np.ptp(crossed((0, 1, 0), (0, 1, 0)))                    # 2.0: parallel, full fringes
np.ptp(crossed((s, 0, -s), (s, 0, s)))                   # 0.0: perpendicular, no fringes at all
```

Two elements change the polarisation of light travelling along z. Like slits and lenses, they have `transmit` and stand on an `OpticalBench`. Angles go from x towards y.

| Class | Description | Key parameters |
|---|---|---|
| `Polariser` | keeps the part of **E** along its axis | `angle` |
| `WavePlate` | delays the part of **E** perpendicular to its fast axis | `delay`: π/2 for a quarter-wave plate, π for a half-wave one; `angle` |

```python
from eigora.em import Polariser, WavePlate

straight = plane_wave(screen, omega, polarisation=(1, 0, 0))
dark = Polariser(np.pi / 2).transmit(straight)
bright = Polariser(np.pi / 2).transmit(Polariser(np.pi / 4).transmit(straight))
dark.intensity()[0], bright.intensity()[0]               # 0.0, 0.125: a third polariser brings light back

left = WavePlate(np.pi / 2, -np.pi / 4).transmit(straight)
left.values[1, 0] / left.values[0, 0]                    # 1j: left circular
```

---

## Propagation

A wave in vacuum is a sum of plane waves e^{i(αx + βy + γz)}, with γ² = k² − α² − β². Its values on one plane give the amplitude of each, by a Fourier transform, and so the field everywhere after that plane.

| Function | Returns |
|---|---|
| `angular_spectrum(field, alpha)` | the Fourier transform, at any α. In a plane: `angular_spectrum(field, alpha, beta)` |
| `propagate(field, distance)` | the exact field |
| `fresnel(field, distance)` | γ ≈ k − (α² + β²)/2k: directions close to the z axis |
| `fraunhofer(field, distance)` | the Fourier transform itself, read at α = kx/z: also far away, z ≫ L²/λ |

The last three take the same arguments, so an approximation is judged by swapping one name for another:

```python
from eigora.em import fraunhofer, fresnel

def error(method, z):
    exact = propagate(behind, z).values
    return np.linalg.norm(method(behind, z).values - exact) / np.linalg.norm(exact)

# L²/λ = 16 here
error(fresnel, 16.0), error(fresnel, 160.0)              # 0.250, 0.004
error(fraunhofer, 16.0), error(fraunhofer, 160.0)        # 0.348, 0.024
```

When |α| > k, γ is imaginary: detail finer than the wavelength fades within about a wavelength instead of travelling.

```python
alpha = 1.5 * omega
np.exp(-np.sqrt(alpha**2 - omega**2) * 0.5)              # 0.03 left after half a wavelength
```

`propagate` evaluates the sum by FFT in one of two equal forms, whichever is well sampled: plane waves close to the plane, Huygens wavelets further on. Light leaving the sides of the window is lost, it does not come back in.

---

## Electric and magnetic fields

Given a polarised wave, `propagate` returns the **E** that obeys Maxwell's equations. It uses E_x and E_y on the plane; div **E** = 0 gives E_z. `magnetic_field` takes the same arguments and returns **B**.

| Function | Returns |
|---|---|
| `propagate(field, distance)` | **E**, exact |
| `magnetic_field(field, distance)` | **B**, exact, from the same E_x and E_y |
| `poynting(electric, magnetic)` | the energy flux, time average of **E** × **B** |

```python
from eigora.em import magnetic_field, poynting

across = Slit(width=1.0).transmit(plane_wave(screen, omega, polarisation=(1, 0, 0)))
E, B = propagate(across, 2.0), magnetic_field(across, 2.0)

np.abs(E.values).max(axis=1)                             # [0.69, 0.00, 0.21]: E now has a part along z
poynting(E, B)[2].sum() * screen.dx                      # 0.49: power through this plane, per unit length of slit
```

The field in the opening is taken equal to the incoming one, and E_x and E_y vanish on the rest of the screen, as on a perfect conductor. `fresnel` and `fraunhofer` follow each component on its own: E_z is then only meaningful close to the z axis, where it is small.

---

## Slits

| Class | Description | Key parameters |
|---|---|---|
| `Slit` | One slit, infinite along y | `width`, `x0` |
| `Slits` | n identical slits, up to a grating | `n`, `width`, `spacing`, `x0` |

Openings combine with `+`. For another shape, multiply the values of the field, or subclass `Aperture`.

```python
from eigora.em import Slits, angular_spectrum

theta = np.radians([0.0, 15.0, 30.0])
pair = Slits(n=2, width=0.5, spacing=2.0).transmit(plane_wave(screen, omega))
np.abs(angular_spectrum(pair, omega * np.sin(theta)))    # [1.00, 0.05, 0.90]
```

---

## Lenses and optical benches

| Class | Description | Key parameters |
|---|---|---|
| `Stop` | Round opening centred on the axis | `diameter` |
| `Lens` | Thin lens, phase e^{−ik(x² + y²)/2f} | `focal` (negative if diverging), `diameter` |
| `OpticalBench` | Elements in order along z, lit from the plane z = 0 | list of `(position, element)` |

Rays say where the image is and how large, waves say what it looks like:

```python
from eigora.em import Lens, OpticalBench, Stop

screen = GridND.line(-300.0, 300.0, 3001, name="x")
wave = Slits(n=2, width=6.0, spacing=20.0).transmit(plane_wave(screen, omega))

bench = OpticalBench([(750.0, Lens(500.0))])
image = bench.image()                                    # position 2250, magnification -2
bench.trace(10.0, [-0.02, 0.0, 0.02], image.position)    # [-20, -20, -20]
sharp = bench.propagate(wave, image.position)            # the image itself
blurred = bench.propagate(wave, 1500.0)                  # in front of it
```

An aperture in the middle of the bench filters the image. In the 4f arrangement, two lenses 2f apart, the plane between them holds the Fourier transform of the object:

```python
f = 500.0
low_pass = OpticalBench([(f, Lens(f)), (2 * f, Stop(20.0)), (3 * f, Lens(f))])
smooth = low_pass.propagate(wave, 4 * f)                 # fine detail removed
```

Two limits to keep in mind:

- Benches use the Fresnel approximation, for which a thin lens is perfect and E_z negligible. They show diffraction and blur, not the aberrations of a real lens far from the axis.
- The grid must follow the phase of the lens, which turns faster away from the axis. `Lens` says so when the samples are too far apart.

---

## Sources

Everything above starts from a wave known on a plane. Here the wave comes from known currents: any number of small elements **j** dV, placed and oriented freely. A dipole is one element, an antenna or an array is many.

| Name | Description |
|---|---|
| `Currents(positions, elements, omega)` | the elements, two arrays of shape `(n, 3)`; combine with `+` |
| `Currents.from_density(field)` | samples of a density **j** on a grid: a volume, a sheet or a wire |
| `dipole(moment, omega, position)` | a single element, −iω**p** |

| Method | Returns |
|---|---|
| `fields(grid)` | exact **E** and **B**, as two `Field` |
| `fields_at(x, y, z)` | the same at any points, as two arrays |
| `potential(grid)`, `potential_at(x, y, z)` | the vector potential **A**: **B** = curl **A**, and **E** = −∂**A**/∂t − ∇V |
| `far_field(direction)` | the amplitude **F** in **E** = **F** e^{ikr}/r, the Fourier transform of the currents |
| `dipole_approximation()` | the source replaced by a single dipole, to use as any other source |

```python
from eigora.em import Currents, dipole

region = GridND.uniform([(-4, 4), (-4, 4)], 200, names=["x", "z"])
electric, magnetic = dipole((0, 0, 1), omega).fields(region)

theta = np.radians([0, 45, 90])                          # directions from z, towards x
u = np.stack([np.sin(theta), 0 * theta, np.cos(theta)])
F = dipole((0, 0, 1), omega).far_field(u)
np.linalg.norm(F, axis=0)                                # [0, 2.22, 3.14]: sin θ, nothing along the axis
```

Give the antennas of an array the phases of a plane wave, and they send it that way:

```python
x = 0.5 * np.arange(8)
target = np.radians(30)
phases = np.exp(1j * omega * np.sin(target) * x)
array = Currents(np.stack([x, 0 * x, 0 * x], axis=1), np.multiply.outer(phases, [0, 1, 0]), omega)

np.linalg.norm(array.far_field((0.5, 0, np.sqrt(0.75))))  # 4.0 at 30°, eight times one antenna
np.linalg.norm(array.far_field((0, 0, 1)))               # 0.0 straight ahead
```

The two approximations are independent, L being the size of the source:

| | exact in r | far away: r ≫ λ, r ≫ L, r ≫ L²/λ |
|---|---|---|
| **whole source** | `source.fields(grid)` | `source.far_field(u)` |
| **small source, L ≪ λ** | `source.dipole_approximation().fields(grid)` | `source.dipole_approximation().far_field(u)` |

The dipole approximation does not improve with distance. For a straight wire with a uniform current, the field is wrong by 0.5% at L = λ/10 and by 12% at L = λ/2.

The time taken grows as the number of elements times the number of points. For a wave known on a plane, `propagate` is much faster.

---

## Scattering

An object much smaller than the wavelength becomes a dipole **p** = α**E** when light reaches it, and the scattered wave is what it sends. `scatter` returns these induced dipoles as a `Currents`, so the fields and the far field are those of any source.

| Function | Description |
|---|---|
| `scatter(positions, polarisability, omega, direction, polarisation)` | dipoles induced by a plane wave in any number of objects |
| `structure_factor(q, positions, weights)` | S(**q**), the sum of e^{−i**q**·**r**} over the objects: how their waves interfere, whatever each object is |
| `bound_electron(omega, resonance, damping, strength)` | polarisability α(ω) of an electron held by a spring, strength = q²/ε₀m |

```python
from eigora.em import bound_electron, scatter, structure_factor

drop = scatter([(0, 0, 0)], 0.01, omega)                 # light along z, E along x
total = plane_wave(region, omega, polarisation=(1, 0, 0)) + drop.fields(region)[0]

np.sum(np.abs(drop.far_field((0, 0, 1))) ** 2)           # 0.00099: differential cross section, straight ahead
np.sum(np.abs(drop.far_field((1, 0, 0))) ** 2)           # 0.0: nothing along E
```

The electron has three regimes: ω⁴ far below resonance (Rayleigh, the blue sky), constant far above (Thomson, X rays), and a peak limited by the damping in between.

With many objects, the waves they send interfere, and the far field is the Fourier transform of their positions at **q** = **k**_d − **k**_i, the structure factor. A crystal gives sharp Bragg peaks, a disordered cloud does not:

```python
cell = GridND.cube(1.25 * 2.5, 6)                        # 6 × 6 × 6 atoms, 1.25 wavelength apart
crystal = np.stack([c.ravel() for c in cell.coordinates()], axis=1)
s, c = 0.4, np.sqrt(0.84)                                # Bragg: 2 × 1.25 × s = 1 wavelength
peak = scatter(crystal, 0.01, omega, (-s, 0, c), (0, 1, 0)).far_field((s, 0, c))
np.linalg.norm(peak) / np.linalg.norm(drop.far_field((0, 0, 1)))   # 216: every atom in phase

q = omega * (np.array([s, 0, c]) - np.array([-s, 0, c]))     # 2π/1.25 along x: a vector of the reciprocal lattice
abs(structure_factor(q, crystal))                        # 216
```

Two limits to keep in mind:

- This is single scattering: each object feels the incoming wave only, not what its neighbours scatter.
- An object cannot scatter more than it receives: |α| stays below 6π/k³, or 0.076 λ³. `scatter` does not check it.
