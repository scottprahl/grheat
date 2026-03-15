"""Shared defaults, validation helpers, and base class for grheat models.

Provides constants, validation functions, and the ``HeatSource`` base class
with shared initialization, string formatting, and scalar/array dispatch
logic used by all concrete heat-source classes in the ``grheat`` package.
"""

from __future__ import annotations

import operator

import numpy as np

water_heat_capacity = 4.184 * 1e6  # J/degree / m**3
water_thermal_diffusivity = 0.14558 * 1e-6  # m**2/s


def validate_positive(name: str, value: float) -> float:
    """Return a validated positive scalar value.

    Args:
        name: Parameter name used in error messages.
        value: Value to validate.

    Returns:
        The original value when it is strictly positive.
    """
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def validate_positive_int(name: str, value: int) -> int:
    """Return a validated positive integer value.

    Args:
        name: Parameter name used in error messages.
        value: Value to validate.

    Returns:
        The validated integer value.
    """
    try:
        integer = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc

    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def validate_pulse_duration(t_pulse: float) -> float:
    """Validate a pulse duration before dividing by it.

    Args:
        t_pulse: Pulse duration in seconds.

    Returns:
        The original pulse duration when it is strictly positive.
    """
    if t_pulse <= 0:
        raise ValueError("Pulse duration (%f) must be positive" % t_pulse)
    return t_pulse


class HeatSource:
    """Base class for Green's function heat transfer solutions.

    Subclasses represent specific source geometries (point, line, plane, etc.)
    and must implement their own ``_instantaneous`` and ``_continuous`` private
    methods containing the physics for that geometry.

    Attributes:
        tp: Time(s) at which the source impulse occurs [seconds].
        diffusivity: Thermal diffusivity of the medium [m^2/s].
        capacity: Volumetric heat capacity of the medium [J/degree/m^3].
        boundary: Boundary condition at z=0.
    """

    def __init__(
        self,
        *,
        tp: float | np.ndarray = 0,
        diffusivity: float = water_thermal_diffusivity,
        capacity: float = water_heat_capacity,
        boundary: str = "infinite",
    ) -> None:
        """Initialize common heat-source properties.

        Args:
            tp: Time at which the source impulse occurs [seconds].
            diffusivity: Thermal diffusivity of the medium [m^2/s].
            capacity: Volumetric heat capacity of the medium [J/degree/m^3].
            boundary: Boundary condition at z=0.
                Must be ``'infinite'``, ``'adiabatic'``, or ``'zero'``.

        Raises:
            ValueError: If *boundary* is not a recognized value.
        """
        self.tp = tp
        self.diffusivity = diffusivity
        self.capacity = capacity
        self.boundary = boundary.lower()
        if self.boundary not in ["infinite", "adiabatic", "zero"]:
            raise ValueError("boundary must be 'infinite', 'adiabatic', or 'zero'")

    def _str_common(self) -> str:
        """Return the shared property lines for ``__str__``."""
        return (
            f"tp: {self.tp} seconds\n"
            f"diffusivity: {self.diffusivity} m^2/s\n"
            f"capacity: {self.capacity} J/degree/m^3\n"
            f"boundary: {self.boundary}\n"
        )

    def _dispatch_over_t_and_tp(self, t, fn):
        """Iterate over *t* and *self.tp*, summing ``fn(t_scalar, tp_scalar)``.

        Args:
            t: Scalar or array of observation times.
            fn: Callable ``(t, tp) -> scalar_or_array`` that computes the
                contribution for a single ``(t, tp)`` pair.

        Returns:
            Scalar when *t* is scalar, otherwise an array matching *t*.
        """
        if np.isscalar(t):
            T = 0.0
            if np.isscalar(self.tp):
                T += fn(t, self.tp)
            else:
                for tp in self.tp:
                    T += fn(t, tp)
        else:
            T = np.zeros_like(t, dtype=float)
            for i, tt in enumerate(t):
                if np.isscalar(self.tp):
                    T[i] += fn(tt, self.tp)
                else:
                    for tp in self.tp:
                        T[i] += fn(tt, tp)
        return T
