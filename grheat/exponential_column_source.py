"""Green's function solutions for exponentially decaying vertical source columns.

This module provides solutions for heat transfer from point illumination of an
absorbing semi-infinite medium. The solutions are based on the mathematical
formulations provided in Carslaw and Jaeger.

The ``ExponentialColumnSource`` class represents a vertical column of point
sources beneath ``(xp, yp)`` whose strength decays exponentially with depth. The
medium's surface is defined by ``z = 0``. The class provides methods to
calculate the temperature rise at any position ``(x, y, z)`` at a specified
time ``t`` for several temporal source profiles.

Calculations are done using exponential quadrature along the source depth.

Supported source profiles:

- **Instantaneous**: Instantaneous pulse of light at a surface point.
- **Continuous**: Continuous illumination of a surface point.
- **Pulsed**: Finite-duration illumination of a surface point.

Each profile can be analyzed under different boundary conditions at ``z = 0``:

- ``'infinite'``: No boundary (infinite medium).
- ``'adiabatic'``: No heat flow across the boundary.
- ``'zero'``: Boundary is fixed at ``T = 0``.

More documentation at <https://grheat.readthedocs.io>
"""

from __future__ import annotations

import numpy as np

from ._base import (
    HeatSource,
    validate_positive,
    validate_positive_int,
    water_heat_capacity,
    water_thermal_diffusivity,
)
from .point_source import Point

__all__ = ["ExponentialColumnSource"]


class ExponentialColumnSource(HeatSource):
    """Green's function solutions for an exponentially weighted vertical source column.

    Quadrature scheme
    -----------------
    The continuous exponential column is approximated by *N* discrete point
    sources placed at depths ``z_k = (1/mu_a) * ln(2k)`` with weights that
    capture the exponential decay.  The total quadrature weight sums to
    ``(1/mu_a) * 2N/(2N+1)``, so the fraction of the integral captured is
    ``2N/(2N+1)``.  Practical truncation errors:

    * *N* = 10  ->  95.2 % of weight captured  (4.8 % truncation error)
    * *N* = 50  ->  99.0 % of weight captured  (1.0 % truncation error)
    * *N* = 100 ->  99.5 % of weight captured  (0.5 % truncation error)

    The default ``n_quad=100`` is adequate for most applications.  Use
    :meth:`check_convergence` to verify that the quadrature is sufficient for
    a specific set of parameters.
    """

    def __init__(
        self,
        mu_a: float,
        xp: float,
        yp: float,
        diffusivity: float = water_thermal_diffusivity,
        capacity: float = water_heat_capacity,
        boundary: str = "infinite",
        n_quad: int = 100,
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
            boundary: Boundary condition label stored on the instance.
                Defaults to ``"infinite"``.
            n_quad: Number of quadrature points used to approximate the
                exponentially distributed source depth.  Higher values improve
                accuracy at the cost of computation time.  The weight
                truncation error is ``1/(2N+1)``.  Defaults to ``100``.
                See :meth:`check_convergence`.
        """
        super().__init__(tp=0, diffusivity=diffusivity, capacity=capacity, boundary=boundary)
        self.mu_a = validate_positive("mu_a", mu_a)
        self.xp = xp
        self.yp = yp
        self.n_quad = validate_positive_int("n_quad", n_quad)

        # place source points for exponential quadrature
        k = np.arange(1, self.n_quad + 1)
        self.zp = (1 / self.mu_a) * np.log(2 * k)
        self.point = Point(xp, yp, self.zp, boundary=self.boundary)
        self.weights = (1 / self.mu_a) * (1 / (2 * k - 1) - 1 / (2 * k + 1))

    def instantaneous(self, x: float, y: float, z: float, t: float | np.ndarray) -> float | np.ndarray:
        """
        Calculate temperature rise due to a 1J instant point source at time(s) t.

        Args:
            x: x-coordinate for temperature calculation [meters].
            y: y-coordinate for temperature calculation [meters].
            z: z-coordinate for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].

        Returns:
            Temperature increase at the requested point(s) [°C].
        """
        T = 0.0

        for w, zp in zip(self.weights, self.zp):
            # the contribution from each point source self.zp
            self.point.zp = zp
            integrand = self.point.instantaneous(x, y, z, t) * np.exp(-self.mu_a * zp)
            T = T + w * integrand

        return T * self.mu_a / self.capacity

    def continuous(self, x: float, y: float, z: float, t: float | np.ndarray) -> float | np.ndarray:
        """
        Calculate temperature rise due to 1 W of continuous surface point illumination.

        The point source turns on at t=0.

        Args:
            x: x-coordinate for temperature calculation [meters].
            y: y-coordinate for temperature calculation [meters].
            z: z-coordinate for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].

        Returns:
            Temperature increase at the requested point(s) [°C].
        """
        T = 0.0

        for w, zp in zip(self.weights, self.zp):
            # the contribution from each point source self.zp
            self.point.zp = zp
            integrand = self.point.continuous(x, y, z, t) * np.exp(-self.mu_a * zp)
            T = T + w * integrand

        return T * self.mu_a / self.capacity

    def pulsed(
        self, x: float, y: float, z: float, t: float | np.ndarray, t_pulse: float
    ) -> float | np.ndarray:
        """
        Calculate temperature rise due to a finite pulse of surface point illumination.

        Args:
            x: x-coordinate for temperature calculation [meters].
            y: y-coordinate for temperature calculation [meters].
            z: z-coordinate for temperature calculation [meters].
            t: Time(s) at which the temperature is desired [seconds].
            t_pulse: Duration of the irradiance pulse [seconds].

        Returns:
            Temperature increase at the requested point(s) [°C].

        Typical usage::

            import grheat
            import numpy as np
            import matplotlib.pyplot as plt

            t = np.linspace(0, 500, 100) / 1000   # seconds
            mu_a = 0.25 * 1000                      # 1/m
            x, y, z = 0, 0, 0                         # meters
            xp,yp = 0, 0                           # meters
            t_pulse = 0.100                       # seconds

            medium = grheat.ExponentialColumnSource(mu_a, xp, yp)
            T = medium.pulsed(x, y, z, t, t_pulse)

            plt.plot(t * 1000, T, color='blue')
            plt.xlabel("Time (ms)")
            plt.ylabel("temperature Increase (°C)")
            plt.title("1J pulse lasting %.0f ms" % t_pulse)
            plt.show()

        """
        T = 0.0

        for w, zp in zip(self.weights, self.zp):
            # the contribution from each point source self.zp
            self.point.zp = zp
            integrand = self.point.pulsed(x, y, z, t, t_pulse) * np.exp(-self.mu_a * zp)
            T = T + w * integrand

        return T * self.mu_a / self.capacity

    def check_convergence(
        self,
        x: float,
        y: float,
        z: float,
        t: float | np.ndarray,
    ) -> float:
        """Estimate quadrature convergence by comparing against a finer grid.

        Computes the instantaneous temperature with the current ``n_quad`` and
        with ``2 * n_quad``, then returns the maximum absolute relative
        difference.  A return value below 0.01 (1 %) typically indicates
        adequate convergence.

        Args:
            x: x-coordinate for temperature calculation [meters].
            y: y-coordinate for temperature calculation [meters].
            z: z-coordinate for temperature calculation [meters].
            t: Time(s) at which to evaluate convergence [seconds].

        Returns:
            Maximum absolute relative difference between the two resolutions.
        """
        T_current = self.instantaneous(x, y, z, t)

        finer = ExponentialColumnSource(
            mu_a=self.mu_a,
            xp=self.xp,
            yp=self.yp,
            diffusivity=self.diffusivity,
            capacity=self.capacity,
            boundary=self.boundary,
            n_quad=2 * self.n_quad,
        )
        T_finer = finer.instantaneous(x, y, z, t)

        with np.errstate(divide="ignore", invalid="ignore"):
            rel_diff = np.where(T_finer == 0, 0.0, np.abs((T_current - T_finer) / T_finer))

        return float(np.max(rel_diff))
