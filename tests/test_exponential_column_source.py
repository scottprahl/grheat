#! /usr/bin/env python3
"""Regression tests for exponential-column-source Green's function solutions.

Expected values (in °C, water properties) come from the independent reference in
tests/test_physverify.py: the Carslaw & Jaeger 10.2(5) depth integral of the point source done
with scipy.integrate.quad, and its 10.4(1) time integral for continuous and pulsed sources.
"""

import numpy as np
import pytest

import grheat


def make_source():
    """Create a reusable exponential-column source for tests."""
    return grheat.ExponentialColumnSource(mu_a=1 * 1000, xp=0, yp=0, boundary="infinite")


class TestExponentialColumnSourceInstant:
    """Check instantaneous exponential-column-source solutions."""

    def test_instantaneous_scalar(self):
        """Verify scalar instantaneous temperatures for an exponential column source."""
        x, y, z, t = 0.0001, 0, 0, 1
        expected_temperature = 43.78255
        temperature = make_source().instantaneous(x, y, z, t)
        assert temperature == pytest.approx(expected_temperature, rel=1e-6)

    def test_instantaneous_array_time(self):
        """Verify vectorized instantaneous temperatures for an exponential column source."""
        x, y, z = 0.0001, 0, 0
        t = np.array([1, 2, 3, 4, 5])
        expected_temperature = np.array([43.78255, 19.29796, 11.72718, 8.16548, 6.1362])
        temperature = make_source().instantaneous(x, y, z, t)
        np.testing.assert_allclose(temperature, expected_temperature, rtol=1e-5)


class TestExponentialColumnSourceContinuous:
    """Check continuous exponential-column-source solutions."""

    def test_continuous_scalar(self):
        """Verify scalar continuous temperatures for an exponential column source."""
        x, y, z, t = 0.0001, 0, 0, 3
        expected_temperature = 235.6574
        temperature = make_source().continuous(x, y, z, t)
        assert temperature == pytest.approx(expected_temperature, rel=1e-6)

    def test_continuous_array_time(self):
        """Verify vectorized continuous temperatures for an exponential column source."""
        x, y, z = 0.0001, 0, 0
        t = np.array([1, 2, 3, 4, 5])
        expected_temperature = np.array([192.0851, 220.6934, 235.6574, 245.4174, 252.4849])
        temperature = make_source().continuous(x, y, z, t)
        np.testing.assert_allclose(temperature, expected_temperature, rtol=1e-5)


class TestExponentialColumnSourcePulsed:
    """Check pulsed exponential-column-source solutions."""

    def test_pulsed_scalar(self):
        """Verify scalar pulsed temperatures for an exponential column source."""
        x, y, z, t, t_pulse = 0.0001, 0, 0, 1, 0.5
        expected_temperature = 63.59241
        temperature = make_source().pulsed(x, y, z, t, t_pulse)
        assert temperature == pytest.approx(expected_temperature, rel=1e-6)

    def test_pulsed_array_time(self):
        """Verify vectorized pulsed temperatures for an exponential column source."""
        x, y, z, t_pulse = 0.0001, 0, 0, 0.5
        t = np.array([1, 2, 3, 4, 5])
        expected_temperature = np.array([63.59241, 22.86771, 13.11426, 8.88008, 6.563862])
        temperature = make_source().pulsed(x, y, z, t, t_pulse)
        np.testing.assert_allclose(temperature, expected_temperature, rtol=1e-5)


class TestExponentialColumnSourceBoundaries:
    """Check boundary-condition behavior for an exponential column source."""

    def test_zero_boundary_keeps_surface_at_zero(self):
        """Verify the zero boundary enforces zero temperature at the surface."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="zero")
        x = np.linspace(-0.001, 0.001, 11)
        temperature = source.pulsed(x, 0, 0, 1.0, 0.5)
        np.testing.assert_allclose(temperature, 0.0, atol=1e-12)

    def test_adiabatic_boundary_is_symmetric_above_and_below(self):
        """Verify the adiabatic boundary mirrors temperatures across the surface."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="adiabatic")
        x = np.linspace(-0.001, 0.001, 11)
        temperature_above = source.pulsed(x, 0, 0.0002, 1.0, 0.5)
        temperature_below = source.pulsed(x, 0, -0.0002, 1.0, 0.5)
        np.testing.assert_allclose(temperature_above, temperature_below, rtol=1e-8, atol=1e-12)

    def test_zero_boundary_instantaneous_scalar(self):
        """Verify zero boundary gives zero temperature at surface for instantaneous source."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="zero")
        temperature = source.instantaneous(0, 0, 0, 1.0)
        assert temperature == pytest.approx(0.0, abs=1e-12)

    def test_zero_boundary_instantaneous_time_array(self):
        """Verify zero boundary gives zero at surface for all times."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="zero")
        t = np.linspace(0.1, 5, 10)
        temperature = source.instantaneous(0, 0, 0, t)
        np.testing.assert_allclose(temperature, 0.0, atol=1e-12)

    def test_zero_boundary_continuous_scalar(self):
        """Verify zero boundary gives zero at surface for continuous source."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="zero")
        temperature = source.continuous(0, 0, 0, 1.0)
        assert temperature == pytest.approx(0.0, abs=1e-12)

    def test_zero_boundary_continuous_time_array(self):
        """Verify zero boundary gives zero at surface for continuous source at all times."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="zero")
        t = np.linspace(0.1, 5, 10)
        temperature = source.continuous(0, 0, 0, t)
        np.testing.assert_allclose(temperature, 0.0, atol=1e-12)

    def test_adiabatic_instantaneous_symmetry(self):
        """Verify adiabatic boundary mirrors instantaneous temperatures across surface."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="adiabatic")
        t_above = source.instantaneous(0, 0, +0.0002, 1.0)
        t_below = source.instantaneous(0, 0, -0.0002, 1.0)
        assert t_above == pytest.approx(t_below, abs=1e-8)

    def test_adiabatic_continuous_symmetry(self):
        """Verify adiabatic boundary mirrors continuous temperatures across surface."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="adiabatic")
        t_above = source.continuous(0, 0, +0.0002, 1.0)
        t_below = source.continuous(0, 0, -0.0002, 1.0)
        assert t_above == pytest.approx(t_below, abs=1e-8)

    def test_adiabatic_instantaneous_symmetry_time_array(self):
        """Verify adiabatic symmetry holds at all times for instantaneous source."""
        source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, boundary="adiabatic")
        t = np.array([0.5, 1, 2, 5])
        t_above = source.instantaneous(0, 0, +0.0002, t)
        t_below = source.instantaneous(0, 0, -0.0002, t)
        np.testing.assert_allclose(t_above, t_below, rtol=1e-8, atol=1e-12)


class TestExponentialColumnSourceArrayInputs:
    """Check that spatial array inputs work for all source profiles."""

    def test_instantaneous_meshgrid(self):
        """Verify instantaneous source works with meshgrid spatial inputs."""
        source = make_source()
        xx, yy = np.meshgrid(
            np.arange(-0.0005, 0.0005, 0.0001),
            np.arange(-0.0005, 0.0005, 0.0001),
        )
        temperature = source.instantaneous(xx, yy, 0, 1.0)
        assert temperature.shape == xx.shape

    def test_continuous_meshgrid(self):
        """Verify continuous source works with meshgrid spatial inputs."""
        source = make_source()
        xx, yy = np.meshgrid(
            np.arange(-0.0005, 0.0005, 0.0001),
            np.arange(-0.0005, 0.0005, 0.0001),
        )
        temperature = source.continuous(xx, yy, 0, 1.0)
        assert temperature.shape == xx.shape

    def test_pulsed_meshgrid(self):
        """Verify pulsed source works with meshgrid spatial inputs."""
        source = make_source()
        xx, yy = np.meshgrid(
            np.arange(-0.0005, 0.0005, 0.0001),
            np.arange(-0.0005, 0.0005, 0.0001),
        )
        temperature = source.pulsed(xx, yy, 0, 1.0, 0.5)
        assert temperature.shape == xx.shape


class TestExponentialColumnSourceInstantVsPulsed:
    """Compare short pulses against instantaneous column-source results."""

    def test_short_pulse_matches_instantaneous_scalar(self):
        """A very short pulse should approximate the instantaneous result."""
        source = make_source()
        x, y, z, t = 0.0001, 0, 0, 1.0
        t1 = source.instantaneous(x, y, z, t)
        t2 = source.pulsed(x, y, z, t, 0.00001)
        assert t1 == pytest.approx(t2, rel=1e-3)

    def test_short_pulse_matches_instantaneous_time_array(self):
        """A very short pulse should approximate the instantaneous result for time arrays."""
        source = make_source()
        x, y, z = 0.0001, 0, 0
        t = np.array([1, 2, 3, 5])
        t1 = source.instantaneous(x, y, z, t)
        t2 = source.pulsed(x, y, z, t, 0.00001)
        np.testing.assert_allclose(t1, t2, rtol=1e-3)


class TestExponentialColumnSourceDeprecations:
    """The depth integral is now exact, so the quadrature controls are deprecated."""

    def test_n_quad_warns(self):
        """Passing n_quad should warn and not change the result."""
        with pytest.warns(DeprecationWarning, match="n_quad"):
            source = grheat.ExponentialColumnSource(mu_a=1000, xp=0, yp=0, n_quad=5)
        assert source.instantaneous(0.0001, 0, 0, 1.0) == make_source().instantaneous(0.0001, 0, 0, 1.0)

    def test_check_convergence_warns_and_returns_zero(self):
        """check_convergence should warn and report zero difference."""
        with pytest.warns(DeprecationWarning, match="check_convergence"):
            assert make_source().check_convergence(0.0001, 0, 0, np.array([0.5, 1.0])) == 0.0


class TestExponentialColumnSourceContinuousExtended:
    """Extended continuous-source tests."""

    def test_continuous_increases_with_time(self):
        """Temperature from a continuous source should increase monotonically."""
        source = make_source()
        t = np.array([0.5, 1, 2, 5, 10])
        temperature = source.continuous(0.0001, 0, 0, t)
        assert np.all(np.diff(temperature) > 0)

    def test_continuous_zero_or_negative_time(self):
        """Temperature should be zero at t <= 0."""
        source = make_source()
        assert source.continuous(0.0001, 0, 0, 0) == 0
        assert source.continuous(0.0001, 0, 0, -1) == 0

    def test_continuous_matches_summed_instantaneous(self):
        """Continuous result should approximate the integral of instantaneous."""
        source = make_source()
        x, y, z = 0.0001, 0, 0
        t = 1.0
        n_pulses = 50
        t1 = source.continuous(x, y, z, t)

        # Approximate continuous as sum of instantaneous impulses
        tp_values = np.linspace(0, t, n_pulses, endpoint=False)
        dt = tp_values[1] - tp_values[0]
        total = 0.0
        for tp in tp_values:
            total += source.instantaneous(x, y, z, t - tp)
        t2 = total * dt
        assert t1 == pytest.approx(t2, rel=0.05)
