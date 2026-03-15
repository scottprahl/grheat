"""
Heat transfer solutions for a depth-decaying volume source in a semi-infinite medium.

Three types of illumination are supported:

- **Instantaneous**:
  Represents an instantaneous pulse of light on the surface at time(s) ``tp``.

- **Continuous**:
  Represents continuous illumination of the surface starting at time(s) ``tp``.

- **Pulsed**:
  Represents a pulses of light at times ``t=tp`` to ``t=tp+t_pulse``.

Each of these illumination types can be analyzed under different boundary conditions at ``z=0``:

- `'infinite'`: No boundary (infinite medium).
- `'adiabatic'`: No heat flow across the boundary.
- `'zero'`: Boundary is fixed at ``T=0``.

Reference:

Scott A. Prahl "Charts to rapidly estimate temperature following laser irradiation",
`Proc. SPIE 2391, Laser-Tissue Interaction VI, (22 May 1995) <https://doi.org/10.1117/12.209919>`_.

More documentation can be found at <https://grheat.readthedocs.io>
"""

from __future__ import annotations

import numpy as np
import scipy.special

from ._common import (
    validate_positive,
    validate_pulse_duration,
    water_heat_capacity,
    water_thermal_diffusivity,
)


class ExponentialVolumeSource:
    """
    Heat transfer solutions for a uniform surface-driven exponential volume source.

    This class provides solutions for the temperature rise in a semi-infinite medium due
    to uniform illumination over its surface. The illumination is exponentially absorbed
    within the medium, so the volumetric heating is proportional to
    ``mu_a * exp(-mu_a * z)``.

    This is a one-dimensional solution in depth ``z``.

    The solutions are applicable under three different boundary conditions at z=0:
        - 'infinite': No boundary (infinite medium).
        - 'adiabatic': No heat flow across the boundary.
        - 'zero': Boundary is fixed at T=0.

    Attributes:
        mu_a: Exponential attenuation coefficient [1/meters].
        tp: Time of source impulse [seconds].
        diffusivity: Thermal diffusivity [m**2/s].
        capacity: Volumetric heat capacity [J/degree/m**3].
        boundary: Boundary condition at z=0 ('infinite', 'adiabatic', or 'zero').
    """

    def __init__(
        self,
        mu_a: float,
        tp: float | np.ndarray = 0,
        diffusivity: float = water_thermal_diffusivity,
        capacity: float = water_heat_capacity,
        boundary: str = "infinite",
    ) -> None:
        """
        Initialize an exponential heating object.

        Args:
            mu_a: Exponential absorption coefficient, which dictates how the
                illumination attenuates with depth in the medium [1/meters].
            tp: Time of source impulse, which is assumed to be
                instantaneous at tp [seconds]. Defaults to 0.
            diffusivity: Thermal diffusivity of the medium [m**2/s].
                Defaults to water_thermal_diffusivity.
            capacity: Volumetric heat capacity of the medium (𝜌c)
                [J/degree/m**3]. Defaults to water_heat_capacity.
            boundary: Boundary condition at z=0.
                Can be 'infinite', 'adiabatic', or 'zero'. Defaults to 'infinite'.

        Raises:
            ValueError: If the specified boundary condition is not one of the
                recognized types ('infinite', 'adiabatic', 'zero').
        """
        self.mu_a = validate_positive("mu_a", mu_a)  # 1/meter
        self.tp = tp  # seconds
        self.diffusivity = diffusivity  # m**2/s
        self.capacity = capacity  # J/degree/m**3
        self.boundary = boundary.lower()  # infinite, adiabatic, zero
        if self.boundary not in ["infinite", "adiabatic", "zero"]:
            raise ValueError("boundary must be 'infinite', 'adiabatic', or 'zero'")

    def __str__(self) -> str:
        """Return a human-readable summary of volume-source properties.

        Returns:
            Formatted volume-source configuration details.
        """
        return (
            f"ExponentialVolumeSource Properties:\n"
            f"mu_a: {self.mu_a} 1/meters\n"
            f"tp: {self.tp} seconds\n"
            f"diffusivity: {self.diffusivity} m^2/s\n"
            f"capacity: {self.capacity} J/degree/m^3\n"
            f"boundary: {self.boundary}\n"
        )

    def _instantaneous_scalar_no_bndry(self, z: float, t: float, tp: float) -> float:
        """
        Calculate temperature rise due to instant surface exposure (scalar z, t, and tp).

        The radiant exposure occurs instantaneously at time tp.  The resulting
        instant volumetric heating is proportional to mu_a * exp(-mu_a * z) [J/m³].

        Args:
            z: Depth at which the temperature is desired [meters].
            t: Time at which the temperature is desired [seconds].
            tp: Time at which the source impulse occurs [seconds].

        Returns:
            Temperature increase at depth z and time t due to the radiant exposure [°C].
        """
        zeta = self.mu_a * z
        tau = self.mu_a**2 * self.diffusivity * (t - tp)
        scale = self.mu_a / self.capacity

        # before pulse, no temperature rise
        if tau < 0:
            return 0

        # at pulse, exponential heating for positive z
        if tau == 0:
            if z < 0:
                return 0
            return scale * np.exp(-zeta)

        sqrt_tau = np.sqrt(tau)
        zz = zeta / 2 / sqrt_tau
        arg = sqrt_tau - zz

        # stable calculations require erfcx() for positive arg
        if arg >= 0:
            T = 0.5 * scale * np.exp(-(zz**2)) * scipy.special.erfcx(arg)
        else:
            T = 0.5 * scale * np.exp(tau - zeta) * scipy.special.erfc(arg)
        return T

    def _instantaneous_scalar(self, z: float, t: float, tp: float) -> float:
        """
        Calculate temperature rise due to instant surface exposure (scalar z, t, and tp).

        The radiant exposure occurs instantaneously at time tp.  The resulting
        instant volumetric heating is proportional to mu_a * exp(-mu_a * z) [J/m³].

        Args:
            z: Depth at which the temperature is desired [meters].
            t: Time at which the temperature is desired [seconds].
            tp: Time at which the source impulse occurs [seconds].

        Returns:
            Temperature increase at depth z and time t due to the radiant exposure [°C].
        """
        T = self._instantaneous_scalar_no_bndry(z, t, tp)

        if self.boundary != "infinite":
            T1 = self._instantaneous_scalar_no_bndry(-z, t, tp)

            if t > 0:  # only use method of images after pulse
                if self.boundary == "adiabatic":
                    T += T1

                if self.boundary == "zero":
                    T -= T1

        return T

    def _instantaneous(self, z: float | np.ndarray, t: float, tp: float) -> float | np.ndarray:
        """
        Calculate temperature rise due to instant surface exposure (scalar t and tp).

        The radiant exposure occurs instantaneously at time tp.  The resulting
        instant volumetric heating is proportional to mu_a * exp(-mu_a * z) [J/m³].

        Args:
            z: Depth(s) at which the temperature is desired [meters].
            t: Time at which the temperature is desired [seconds].
            tp: Time at which the source impulse occurs [seconds].

        Returns:
            Temperature increase at depth z and time t due to the radiant exposure [°C].
        """
        if np.isscalar(z):
            T = self._instantaneous_scalar(z, t, tp)
        else:
            T = np.zeros_like(z, dtype=float)
            for i, zz in enumerate(z):
                T[i] = self._instantaneous_scalar(zz, t, tp)
        return T

    def instantaneous(self, z: float | np.ndarray, t: float | np.ndarray) -> float | np.ndarray:
        """
        Calculate temperature rise due to an instantaneous exponential volume source.

        This method computes the temperature increase at a specified depth `z` and time `t`
        following an instantaneous radiant exposure of 1 J/m² on the medium's surface.
        Multiply the result of this function by the radiant exposure in J/m² to get the
        temperature increase.

        The method handles scalar or array-like inputs for `z` and `t`, allowing for
        the calculation of temperature increases at multiple depths and/or times.

        The `self.tp` attribute of the ExponentialVolumeSource object specifies the time of the source
        impulse, which is used in the underlying `_instantaneous` method call.

        Args:
            z: Depth(s) at which the temperature is desired [meters].
            t: Time(s) at which the temperature is desired [seconds].

        Returns:
            Temperature increase at the specified depth(s) and time(s) [°C].

        Example:
            .. code-block:: python

                import grheat
                import numpy as np
                import matplotlib.pyplot as plt

                z = 0                                 # meters
                mu_a = 0.25 * 1000                    # 1/m
                tp = 0.1                              # seconds
                radiant_exposure = 1 / (0.01 * 0.01)  # 1 J/cm² = 10⁴ J/m²
                t = np.linspace(0, 500, 100) / 1000   # seconds

                medium = grheat.ExponentialVolumeSource(mua, tp)
                T = medium.instantaneous(z, t) * radiant_exposure

                plt.plot(t * 1000, T, color='blue')
                plt.xlabel("Time (ms)")
                plt.ylabel("Surface Temperature Increase (°C)")
                plt.title("1 J/cm² Instant Radiant Exposure at %.1f seconds" % tp)
                plt.show()
        """
        if np.isscalar(t):
            T = 0  # return a scalar
            if np.isscalar(self.tp):
                T += self._instantaneous(z, t, self.tp)
            else:
                for i, tp in enumerate(self.tp):
                    T += self._instantaneous(z, t, tp)

        else:
            T = np.zeros_like(t, dtype=float)  # return an array
            for i, tt in enumerate(t):
                if np.isscalar(self.tp):
                    T[i] += self._instantaneous(z, tt, self.tp)
                else:
                    for tp in self.tp:
                        T[i] += self._instantaneous(z, tt, tp)
        return T

    def _continuous_scalar_zero(self, z: float, t: float) -> float:
        """Calculate the continuous solution for a fixed-temperature boundary.

        Args:
            z: Depth at which the temperature is evaluated [meters].
            t: Time at which the temperature is evaluated [seconds].

        Returns:
            Temperature rise at ``z`` and ``t`` for the ``zero`` boundary [°C].
        """
        tau = self.mu_a**2 * self.diffusivity * t
        zeta = self.mu_a * z
        scale = 1 / (2 * self.diffusivity * self.capacity * self.mu_a)

        if t <= 0:
            return zeta * 0

        sqrt_tau = np.sqrt(tau)
        zz = zeta / 2 / sqrt_tau

        T = 2 * scipy.special.erfc(zz)
        T -= 2 * np.exp(-zeta)

        # stable calculations require erfcx() for positive arg
        arg = sqrt_tau - zz
        if arg >= 0:
            T += np.exp(-(zz**2)) * scipy.special.erfcx(arg)
        else:
            T += np.exp(tau - zeta) * scipy.special.erfc(arg)

        arg = sqrt_tau + zz
        if arg >= 0:
            T -= np.exp(-(zz**2)) * scipy.special.erfcx(arg)
        else:
            T -= np.exp(tau + zeta) * scipy.special.erfc(arg)

        T *= scale
        return T

    def _continuous_scalar_adiabatic(self, z: float, t: float) -> float:
        """Calculate the continuous solution for an adiabatic boundary.

        Args:
            z: Depth at which the temperature is evaluated [meters].
            t: Time at which the temperature is evaluated [seconds].

        Returns:
            Temperature rise at ``z`` and ``t`` for the adiabatic boundary [°C].
        """
        tau = self.mu_a**2 * self.diffusivity * t
        zeta = self.mu_a * z
        scale = 1 / (2 * self.diffusivity * self.capacity * self.mu_a)

        if t <= 0:
            return zeta * 0

        sqrt_tau = np.sqrt(tau)
        zz = zeta / 2 / sqrt_tau

        T = 4 * np.sqrt(tau / np.pi) * np.exp(-(zz**2))
        T -= 2 * zeta * scipy.special.erfc(zz)
        T -= 2 * np.exp(-zeta)

        # stable calculations require erfcx() for positive arg
        arg = sqrt_tau - zz
        if arg >= 0:
            T += np.exp(-(zz**2)) * scipy.special.erfcx(arg)
        else:
            T += np.exp(tau - zeta) * scipy.special.erfc(arg)

        arg = sqrt_tau + zz
        if arg >= 0:
            T += np.exp(-(zz**2)) * scipy.special.erfcx(arg)
        else:
            T += np.exp(tau + zeta) * scipy.special.erfc(arg)

        T *= scale
        return T

    def _continuous_scalar_infinite(self, z: float, t: float) -> float:
        """Calculate the continuous solution for an infinite medium.

        Args:
            z: Depth at which the temperature is evaluated [meters].
            t: Time at which the temperature is evaluated [seconds].

        Returns:
            Temperature rise at ``z`` and ``t`` with no surface boundary [°C].
        """
        tau = self.mu_a**2 * self.diffusivity * t
        zeta = self.mu_a * z
        scale = 1 / (2 * self.diffusivity * self.capacity * self.mu_a)

        if t <= 0:
            return zeta * 0

        sqrt_tau = np.sqrt(tau)
        zz = zeta / 2 / sqrt_tau

        T = 2 * np.sqrt(tau / np.pi) * np.exp(-(zz**2))

        arg = sqrt_tau - zz
        if arg >= 0:
            T += np.exp(-(zz**2)) * scipy.special.erfcx(arg)
        else:
            T += np.exp(tau - zeta) * scipy.special.erfc(arg)

        if z < 0:
            T += (zeta - 1) * scipy.special.erfc(-zz)
        else:
            T -= 2 * np.exp(-zeta)
            T -= (zeta - 1) * scipy.special.erfc(zz)

        T *= scale
        return T

    def _continuous_scalar(self, z: float, t: float) -> float:
        """Dispatch the continuous scalar solution for the configured boundary.

        Args:
            z: Depth at which the temperature is evaluated [meters].
            t: Time at which the temperature is evaluated [seconds].

        Returns:
            Temperature rise at ``z`` and ``t`` for the configured boundary [°C].
        """
        if self.boundary == "adiabatic":
            return self._continuous_scalar_adiabatic(z, t)

        if self.boundary == "zero":
            return self._continuous_scalar_zero(z, t)

        return self._continuous_scalar_infinite(z, t)

    def _continuous(self, z: float | np.ndarray, t: float) -> float | np.ndarray:
        """
        Calculate temperature rise due to a continuous 1 W/m² surface exposure.

        The method computes the temperature increase at a specified depth `z` and time `t`
        following a continuous radiant exposure of 1 W/m² on the medium's surface. The
        volumetric heating within the medium decreases as mu_a * exp(-mu_a * z) [W/m³],

        The method handles scalar or array-like inputs for `z`, allowing for
        the calculation of temperature increases at multiple depths and/or times.

        Args:
            z: Depth(s) at which the temperature is desired [meters].
            t: Time at which the temperature is desired [seconds].

        Returns:
            Temperature increase at the specified depth(s) and time [°C].
        """
        if np.isscalar(z):
            T = self._continuous_scalar(z, t)
        else:
            T = np.zeros_like(z, dtype=float)
            for i, zz in enumerate(z):
                T[i] = self._continuous_scalar(zz, t)
        return T

    def continuous(self, z: float | np.ndarray, t: float | np.ndarray) -> float | np.ndarray:
        """
        Calculate temperature rise due to steady irradiance driving the volume source.

        The method computes the temperature increase at a specified depth `z` and time `t`
        due to a continuous irradiance of 1 W/m² on the surface. The heating
        starts at t=self.tp and continues to the specified time `t`.

        The volumetric heating within the medium decreases exponentially with depth,
        following the expression: mu_a * exp(-mu_a * z) [W/m³]. Multiply the result
        of this function by the irradiance in W/m² to get the temperature increase.

        The method handles scalar or array-like inputs for `z` and `t`, allowing for
        the calculation of temperature increases at multiple depths and/or times.

        Args:
            z: Depth(s) at which the temperature is desired [meters].
            t: Time(s) at which the temperature is desired [seconds].

        Returns:
            Temperature increase at the specified depth(s) and time(s) [°C].

        Example:
            .. code-block:: python

                import grheat
                import numpy as np
                import matplotlib.pyplot as plt

                z = 0                                 # meters
                mu_a = 0.25 * 1000                    # 1/m
                irradiance = 1 / (0.01 * 0.01)        # 1 W/cm² = 10⁴ W/m²
                t = np.linspace(0, 500, 100) / 1000   # seconds

                medium = grheat.ExponentialVolumeSource(mua)
                T = medium.continuous(z, t) * irradiance

                plt.plot(t * 1000, T, color='blue')
                plt.xlabel("Time (ms)")
                plt.ylabel("Surface Temperature Increase (°C)")
                plt.title("1 W/cm² Surface Irradiance")
                plt.show()
        """
        if np.isscalar(t):
            T = 0  # return a scalar
            if np.isscalar(self.tp):
                T += self._continuous(z, t - self.tp)
            else:
                for i, tp in enumerate(self.tp):
                    T += self._continuous(z, t - tp)

        else:
            T = np.zeros_like(t, dtype=float)  # return an array
            for i, tt in enumerate(t):
                if np.isscalar(self.tp):
                    T[i] += self._continuous(z, tt - self.tp)
                else:
                    for tp in self.tp:
                        T[i] += self._continuous(z, tt - tp)
        return T

    def pulsed(self, z: float | np.ndarray, t: float | np.ndarray, t_pulse: float) -> float | np.ndarray:
        """
        Calculate temperature rise due to pulsed irradiance driving the volume source.

        The method computes the temperature increase at a specified depth `z` and time `t`
        due to a pulsed irradiance of 1 J/m² on the surface. The irradiance
        starts at t=self.tp and continues up to time `t_pulse`. The volumetric heating within
        the medium decreases exponentially with depth, following the expression:
        mu_a * exp(-mu * z) [J/m³].

        Multiply the result of this function by the radiant exposure of the pulse
        in J/m² to get the temperature increase.

        The temperatures are calculated as in Prahl's 1995 SPIE paper, "Charts to rapidly
        estimate temperature following laser irradiation".  The calculations of temperature
        should work for times before, during, and after the pulse.

        Args:
            z: Depth(s) at which the temperature is desired [meters].
            t: Time(s) at which the temperature is desired [seconds].
            t_pulse: Duration of the irradiance pulse [seconds].

        Returns:
            Temperature increase at the specified depth(s) and time(s) [°C].

        Example:
            .. code-block:: python

                import grheat
                import numpy as np
                import matplotlib.pyplot as plt

                z = 0                                 # meters
                mu_a = 0.25 * 1000                    # 1/m
                t_pulse = 0.100                       # seconds
                radiant_exposure = 1 / (0.01 * 0.01)  # 1 J/cm²
                t = np.linspace(0, 500, 100) / 1000   # seconds

                medium = grheat.ExponentialVolumeSource(mua)
                T = medium.pulsed(z, t, t_pulse) * radiant_exposure

                plt.plot(t * 1000, T, color='blue')
                plt.xlabel("Time (ms)")
                plt.ylabel("Surface Temperature Increase (°C)")
                plt.title("1 J/cm² pulse lasting %.0f ms" % t_pulse)
                plt.show()
        """
        validate_pulse_duration(t_pulse)

        T = self.continuous(z, t)
        T -= self.continuous(z, t - t_pulse)
        return T / t_pulse
