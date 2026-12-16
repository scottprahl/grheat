"""Green's function solutions for exponentially decaying vertical source columns.

This module provides solutions for heat transfer from point illumination of an
absorbing semi-infinite medium.

The ``ExponentialColumnSource`` class represents a vertical column of heat
beneath ``(xp, yp)`` whose strength decays as ``mu_a * exp(-mu_a * z)`` with
depth.  The medium's surface is defined by ``z = 0``.  The class provides methods
to calculate the temperature rise at any position ``(x, y, z)`` at a specified
time ``t`` for several temporal source profiles.

Supported source profiles:

- **Instantaneous**: Instantaneous pulse of light at a surface point.
- **Continuous**: Continuous illumination of a surface point.
- **Pulsed**: Finite-duration illumination of a surface point.

Each profile can be analyzed under different boundary conditions at ``z = 0``:

- ``'infinite'``: No boundary (infinite medium).
- ``'adiabatic'``: No heat flow across the boundary.
- ``'zero'``: Boundary is fixed at ``T = 0``.

Method
------
The temperature from an instantaneous point source (Carslaw and Jaeger, 1959,
p. 256, 10.2(2)) factors into a lateral Gaussian and the one-dimensional plane
source kernel (p. 259, 10.3(4)).  Integrating over the exponential depth
distribution (10.2(5)) therefore only touches the depth factor, which is
exactly the ``ExponentialVolumeSource`` solution, so::

    T(x, y, z, t) = exp(-rho**2 / (4 kappa t)) / (4 pi kappa t) * V(z, t)

where ``rho`` is the horizontal distance from ``(xp, yp)`` and ``V`` is the
temperature rise from ``ExponentialVolumeSource`` for 1 J/m².  Image sources
for the boundary conditions act only in ``z`` (10.10), so ``V`` carries them.

The continuous solution is the time integral of the instantaneous one
(10.4(1)), evaluated numerically in ``ln(t)`` with adaptive quadrature.

More documentation at <https://grheat.readthedocs.io>
"""

import warnings

import numpy as np
import scipy.integrate

from ._base import (
    HeatSource,
    validate_positive,
    validate_pulse_duration,
    water_heat_capacity,
    water_thermal_diffusivity,
)
from .exponential_volume_source import ExponentialVolumeSource

__all__ = ["ExponentialColumnSource"]

# Smallest lateral distance used by ``continuous`` and ``pulsed``.  On the column
# axis the continuous solution diverges logarithmically (as for a continuous line
# source); the same 1 micron clip is used by ``Point.distance``.
_RHO_MIN = 1e-6  # meters

# exp(-_EXP_CUTOFF) is negligible; sets the lower time limit of the time integral.
_EXP_CUTOFF = 50.0


class ExponentialColumnSource(HeatSource):
    """Green's function solutions for an exponentially weighted vertical source column.

    One joule (or one watt) is deposited along the vertical line through
    ``(xp, yp)`` with depth density ``mu_a * exp(-mu_a * z)`` [1/m].

    The instantaneous solution is in closed form: a lateral Gaussian times the
    ``ExponentialVolumeSource`` depth solution.  The continuous and pulsed
    solutions integrate it over time.
    """

    def __init__(
        self,
        mu_a: float,
        xp: float,
        yp: float,
        diffusivity: float = water_thermal_diffusivity,
        capacity: float = water_heat_capacity,
        boundary: str = "infinite",
        n_quad: int | None = None,
    ) -> None:
        """Initialize an exponentially weighted vertical source column.

        Args:
            mu_a: Exponential attenuation coefficient of the absorber [1/meters].
            xp: x-coordinate of the source-column origin [meters].
            yp: y-coordinate of the source-column origin [meters].
            diffusivity: Thermal diffusivity of the medium [m^2/s].
                Defaults to ``water_thermal_diffusivity``.
            capacity: Volumetric heat capacity of the medium
                [J/degree/m^3]. Defaults to ``water_heat_capacity``.
            boundary: Boundary condition at z=0.
                Must be ``'infinite'``, ``'adiabatic'``, or ``'zero'``.
                Defaults to ``"infinite"``.
            n_quad: Deprecated and ignored.  The depth integral is now done in
                closed form, so there are no quadrature points.
        """
        super().__init__(tp=0, diffusivity=diffusivity, capacity=capacity, boundary=boundary)
        self.mu_a = validate_positive("mu_a", mu_a)
        self.xp = xp
        self.yp = yp
        if n_quad is not None:
            warnings.warn(
                "n_quad is deprecated and ignored: ExponentialColumnSource now uses a closed form",
                DeprecationWarning,
                stacklevel=2,
            )

    def __str__(self) -> str:
        """Return a human-readable summary of column-source properties.

        Returns:
            Formatted column-source configuration details.
        """
        return (
            f"ExponentialColumnSource Properties:\n"
            f"mu_a: {self.mu_a} 1/meters\n"
            f"xp: {self.xp} meters\n"
            f"yp: {self.yp} meters\n"
        ) + self._str_common()

    def _depth_source(self) -> ExponentialVolumeSource:
        """Return the 1-D depth solution with this column's current properties."""
        return ExponentialVolumeSource(
            self.mu_a, diffusivity=self.diffusivity, capacity=self.capacity, boundary=self.boundary
        )

    def _depth_factor(self, z: float | np.ndarray, t: float) -> np.ndarray:
        """Temperature rise V(z, t) for 1 J/m² of exponential volume heating.

        ``ExponentialVolumeSource`` only accepts scalar or 1-D depths, so the
        distinct depths are evaluated once and mapped back to the shape of *z*.

        Args:
            z: Depth(s) [meters], any shape.
            t: Time since the impulse [seconds], positive scalar.

        Returns:
            Array with the shape of *z* [°C per J/m²].
        """
        zz = np.asarray(z, dtype=float)
        unique, inverse = np.unique(zz, return_inverse=True)
        values = np.asarray(self._depth_source().instantaneous(unique, t), dtype=float)
        return values[inverse].reshape(zz.shape)

    def _rho2(self, x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
        """Return the squared horizontal distance from the column axis [m²]."""
        return (np.asarray(x, dtype=float) - self.xp) ** 2 + (np.asarray(y, dtype=float) - self.yp) ** 2

    def _instantaneous(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        z: float | np.ndarray,
        t: float,
    ) -> float | np.ndarray:
        """Temperature rise at a single time *t* after a 1 J impulse at t=0.

        Args:
            x: x-coordinate(s) [meters].
            y: y-coordinate(s) [meters].
            z: z-coordinate(s) [meters].
            t: Time since the impulse [seconds], scalar.

        Returns:
            Temperature increase [°C], broadcast over *x*, *y*, *z*.
        """
        rho2 = self._rho2(x, y)
        zz = np.asarray(z, dtype=float)
        if t <= 0:
            T = np.zeros(np.broadcast(rho2, zz).shape)
        else:
            dt = self.diffusivity * t
            lateral = np.exp(-rho2 / (4 * dt)) / (4 * np.pi * dt)
            T = lateral * self._depth_factor(zz, t)
        return T.item() if T.ndim == 0 else T

    def instantaneous(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        z: float | np.ndarray,
        t: float | np.ndarray,
    ) -> float | np.ndarray:
        """Calculate temperature rise due to a 1 J instantaneous surface point illumination.

        The energy is deposited at t=0 along the column below ``(xp, yp)`` with
        depth density ``mu_a * exp(-mu_a * z)``.

        Args:
            x: x-coordinate(s) for temperature calculation [meters].
            y: y-coordinate(s) for temperature calculation [meters].
            z: z-coordinate(s) for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].
                If *t* is an array, *x*, *y* and *z* must be scalars.

        Returns:
            Temperature increase at the requested point(s) [°C].

        Example:
            .. code-block:: python

                import grheat
                import numpy as np
                import matplotlib.pyplot as plt

                mu_a = 1000                           # 1/m
                z = np.linspace(0, 0.003, 100)        # meters

                source = grheat.ExponentialColumnSource(mu_a, xp=0, yp=0)

                for t in [0.01, 0.1, 1]:              # seconds
                    T = source.instantaneous(0, 0, z, t)
                    plt.plot(z * 1000, T, label="%g s" % t)

                plt.xlabel("Depth (mm)")
                plt.ylabel("Temperature Increase (°C)")
                plt.title("1 J instant point illumination, on the column axis")
                plt.legend()
                plt.show()
        """
        return self._dispatch_over_t_and_tp(t, lambda tt, tp: self._instantaneous(x, y, z, tt - tp))

    def _continuous(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        z: float | np.ndarray,
        t: float,
    ) -> float | np.ndarray:
        """Temperature rise at a single time *t* from 1 W switched on at t=0.

        Integrates the instantaneous solution over time (Carslaw and Jaeger,
        10.4(1)).  With ``tau = exp(s)`` the integrand
        ``tau * T_inst(tau) = exp(-rho**2/(4 kappa tau)) / (4 pi kappa) * V(z, tau)``
        is bounded and smooth, and it is negligible below
        ``tau = rho**2 / (4 kappa * 50)``.

        Args:
            x: x-coordinate(s) [meters].
            y: y-coordinate(s) [meters].
            z: z-coordinate(s) [meters].
            t: Time since the source was switched on [seconds], scalar.

        Returns:
            Temperature increase [°C], broadcast over *x*, *y*, *z*.
        """
        rho2 = np.maximum(self._rho2(x, y), _RHO_MIN**2)
        zz = np.asarray(z, dtype=float)
        shape = np.broadcast(rho2, zz).shape
        tau_lo = float(np.min(rho2)) / (4 * self.diffusivity * _EXP_CUTOFF)
        if t <= 0 or tau_lo >= t:
            T = np.zeros(shape)
            return T.item() if T.ndim == 0 else T

        def integrand(s):
            tau = np.exp(s)
            lateral = np.exp(-rho2 / (4 * self.diffusivity * tau)) / (4 * np.pi * self.diffusivity)
            return np.broadcast_to(lateral * self._depth_factor(zz, tau), shape)

        # The integrand is at most about mu_a / (4 pi kappa rho c); an absolute tolerance on that scale
        # keeps points where the answer is exactly zero (zero boundary at z=0) from forcing subdivision.
        epsabs = 1e-13 * self.mu_a / (4 * np.pi * self.diffusivity * self.capacity)
        T, _ = scipy.integrate.quad_vec(integrand, np.log(tau_lo), np.log(t), epsabs=epsabs, epsrel=1e-10)
        T = np.asarray(T, dtype=float)
        return T.item() if T.ndim == 0 else T

    def continuous(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        z: float | np.ndarray,
        t: float | np.ndarray,
    ) -> float | np.ndarray:
        """Calculate temperature rise due to 1 W of continuous surface point illumination.

        The illumination turns on at t=0.  On the column axis the exact solution
        is infinite (logarithmically, as for a continuous line source), so the
        horizontal distance is clipped to 1 micron.

        Args:
            x: x-coordinate(s) for temperature calculation [meters].
            y: y-coordinate(s) for temperature calculation [meters].
            z: z-coordinate(s) for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].
                If *t* is an array, *x*, *y* and *z* must be scalars.

        Returns:
            Temperature increase at the requested point(s) [°C].

        Example:
            .. code-block:: python

                import grheat
                import numpy as np
                import matplotlib.pyplot as plt

                mu_a = 1000                           # 1/m
                t = np.linspace(0.01, 1, 50)          # seconds

                source = grheat.ExponentialColumnSource(mu_a, xp=0, yp=0, boundary="adiabatic")

                # 0.1 mm off axis, because on the axis the continuous solution is infinite
                T = source.continuous(0.0001, 0, 0, t)

                plt.plot(t * 1000, T, color='blue')
                plt.xlabel("Time (ms)")
                plt.ylabel("Surface Temperature Increase (°C)")
                plt.title("Continuous 1 W point illumination, 0.1 mm off axis")
                plt.show()
        """
        return self._dispatch_over_t_and_tp(t, lambda tt, tp: self._continuous(x, y, z, tt - tp))

    def pulsed(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
        z: float | np.ndarray,
        t: float | np.ndarray,
        t_pulse: float,
    ) -> float | np.ndarray:
        """Calculate temperature rise due to a 1 J pulse of surface point illumination.

        The energy is delivered uniformly from t=0 to t=t_pulse.  As in
        :meth:`continuous`, the horizontal distance is clipped to 1 micron.

        Args:
            x: x-coordinate(s) for temperature calculation [meters].
            y: y-coordinate(s) for temperature calculation [meters].
            z: z-coordinate(s) for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].
            t_pulse: Duration of the pulse [seconds].

        Returns:
            Temperature increase at the requested point(s) [°C].

        Example:
            .. code-block:: python

                import grheat
                import numpy as np
                import matplotlib.pyplot as plt

                mu_a = 1000                           # 1/m
                t_pulse = 0.100                       # seconds
                t = np.linspace(0.01, 0.5, 50)        # seconds

                source = grheat.ExponentialColumnSource(mu_a, xp=0, yp=0, boundary="adiabatic")
                T = source.pulsed(0.0001, 0, 0, t, t_pulse)

                plt.plot(t * 1000, T, color='blue')
                plt.xlabel("Time (ms)")
                plt.ylabel("Surface Temperature Increase (°C)")
                plt.title("1 J pulse lasting %.0f ms, 0.1 mm off axis" % (t_pulse * 1000))
                plt.show()
        """
        validate_pulse_duration(t_pulse)
        T = self.continuous(x, y, z, t)
        T -= self.continuous(x, y, z, np.subtract(t, t_pulse, dtype=np.float64))
        return T / t_pulse

    def check_convergence(self, x: float, y: float, z: float, t: float | np.ndarray) -> float:
        """Deprecated: the depth integral is now exact, so there is nothing to converge.

        Args:
            x: x-coordinate for temperature calculation [meters].
            y: y-coordinate for temperature calculation [meters].
            z: z-coordinate for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].

        Returns:
            Always ``0.0``.
        """
        del x, y, z, t
        warnings.warn(
            "check_convergence is deprecated: ExponentialColumnSource now uses a closed form",
            DeprecationWarning,
            stacklevel=2,
        )
        return 0.0
