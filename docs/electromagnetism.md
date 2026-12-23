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

A plane wave goes in any direction **u**, set by `angle`, measured from z, and `azimuth`, the side it leans to: 0 towards x, π/2 towards y.

Light is a vector wave: **E** and **B** are perpendicular to **u** and to each other, with **B** = **u** × **E**. Give `plane_wave` a polarisation (a, b) and its values gain a first axis for the x, y and z components:

**E** = (a **e**₁ + b **e**₂) e^{i**k**·**r**}, where **e**₁ is in the plane of z and **u**, and **e**₂ is perpendicular to z. With no azimuth, **e**₁ = (cos θ, 0, −sin θ) and **e**₂ = **e**_y.

| Polarisation | (a, b) |
|---|---|
| Linear | same phase, up to a sign: `(1, 0)`, `(0.6, 0.8)` |
| Left circular, right circular | `LEFT` = (1, i)/√2, `RIGHT` = (1, −i)/√2 |
| Elliptic | anything else |

Left means counterclockwise for the observer who receives the light.

```python
from eigora.em import LEFT

line = GridND.line(0.0, 3.0, 301, name="z")
a, b = LEFT
electric = plane_wave(line, omega, polarisation=(a, b))
magnetic = plane_wave(line, omega, polarisation=(-b, a))

electric.values.shape                                    # (3, 301)
np.linalg.norm(electric.at(0.1), axis=0)                 # 0.707 everywhere: E turns, its length stays
```

Waves add with `+`, and their fields interfere only as far as they are parallel. Two waves crossing at a right angle:

```python
def crossed(polarisation):
    left, right = (plane_wave(screen, omega, angle, polarisation=polarisation) for angle in (np.pi / 4, -np.pi / 4))
    return (left + right).intensity()

np.ptp(crossed((0, 1)))                                  # 2.0: both along y, full fringes
np.ptp(crossed((1, 0)))                                  # 0.0: perpendicular, no fringes at all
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

- Benches use the Fresnel approximation, for which a thin lens is perfect. They show diffraction and blur, not the aberrations of a real lens far from the axis.
- The grid must follow the phase of the lens, which turns faster away from the axis. `Lens` says so when the samples are too far apart.
