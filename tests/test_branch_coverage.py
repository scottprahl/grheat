"""Tests for branches the per-source test files do not reach.

* image sources in the instantaneous solutions of Point, Line, and Plane
* a time array combined with a list of source times
* the large-depth and above-surface (z < 0) cases of the zero-boundary and
  adiabatic ExponentialVolumeSource continuous solutions
* ExponentialVolumeSource.instantaneous at the moment of the impulse
* t <= 0 and __str__ for ExponentialColumnSource
"""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest
import scipy.integrate

import grheat

T_OBS = 0.5
DEPTH = 0.001

SOURCES = {
    "point": (
        lambda b, tp=0: grheat.Point(0, 0, DEPTH, tp=tp, boundary=b),
        lambda s, z, t: s.instantaneous(0, 0, z, t),
    ),
    "line": (
        lambda b, tp=0: grheat.Line(0, DEPTH, tp=tp, boundary=b),
        lambda s, z, t: s.instantaneous(0, z, t),
    ),
    "plane": (lambda b, tp=0: grheat.Plane(DEPTH, tp=tp, boundary=b), lambda s, z, t: s.instantaneous(z, t)),
}


@pytest.mark.parametrize("kind", SOURCES)
def test_instantaneous_adiabatic_doubles_at_surface(kind):
    make, inst = SOURCES[kind]
    infinite = inst(make("infinite"), 0.0, T_OBS)
    adiabatic = inst(make("adiabatic"), 0.0, T_OBS)
    assert infinite > 0
    assert adiabatic == pytest.approx(2 * infinite, rel=1e-12)


@pytest.mark.parametrize("kind", SOURCES)
def test_instantaneous_zero_vanishes_at_surface(kind):
    make, inst = SOURCES[kind]
    assert inst(make("zero"), 0.0, T_OBS) == pytest.approx(0, abs=1e-12)
    assert inst(make("zero"), DEPTH, T_OBS) > 0


@pytest.mark.parametrize("kind", SOURCES)
@pytest.mark.parametrize("boundary", ["adiabatic", "zero"])
def test_instantaneous_image_is_mirror_of_source(kind, boundary):
    """The image term alone is the infinite-medium source reflected through z = 0."""
    make, inst = SOURCES[kind]
    z = 0.0004
    sign = 1 if boundary == "adiabatic" else -1
    image = inst(make(boundary), z, T_OBS) - inst(make("infinite"), z, T_OBS)
    reflected = inst(make("infinite"), -z, T_OBS)
    assert image == pytest.approx(sign * reflected, rel=1e-12)


@pytest.mark.parametrize("kind", SOURCES)
def test_instantaneous_before_source_time_is_zero(kind):
    make, inst = SOURCES[kind]
    assert inst(make("zero", tp=1.0), DEPTH, 0.5) == 0


@pytest.mark.parametrize("kind", SOURCES)
def test_time_array_with_several_source_times(kind):
    make, inst = SOURCES[kind]
    tps = [0.0, 0.1, 0.3]
    t = np.array([0.05, 0.2, 0.5])
    combined = inst(make("adiabatic", tp=tps), 0.0002, t)
    expected = sum(inst(make("adiabatic", tp=tp), 0.0002, t) for tp in tps)
    np.testing.assert_allclose(combined, expected, rtol=1e-12)
    assert combined.shape == t.shape


def _zero_continuous_by_quadrature(source, z, t):
    value, _ = scipy.integrate.quad(lambda s: source.instantaneous(z, s), 0, t, limit=200)
    return value


@pytest.mark.parametrize("z", [0.0005, 0.002, 0.005])
def test_volume_zero_continuous_deep_and_shallow(z):
    """Deep points at short times take the erfc branch; check both against the time integral."""
    source = grheat.ExponentialVolumeSource(1000, boundary="zero")
    t = 0.01
    expected = _zero_continuous_by_quadrature(source, z, t)
    assert source.continuous(z, t) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("z", [0.0005, 0.005])
def test_volume_zero_continuous_is_odd_in_z(z):
    """Above the surface the zero-boundary solution is -T(-z) (C&J 10.10)."""
    source = grheat.ExponentialVolumeSource(1000, boundary="zero")
    t = 0.01
    assert source.continuous(-z, t) == pytest.approx(-source.continuous(z, t), rel=1e-12)
    assert source.continuous(-z, t) == pytest.approx(_zero_continuous_by_quadrature(source, -z, t), rel=1e-6)


def test_column_instantaneous_at_t_zero_is_zero():
    source = grheat.ExponentialColumnSource(1000, 0, 0)
    x = np.linspace(-0.001, 0.001, 4)
    T = source.instantaneous(x, 0, 0.0005, 0.0)
    np.testing.assert_array_equal(T, np.zeros_like(x))


def test_column_str_includes_core_properties():
    source = grheat.ExponentialColumnSource(500, 0.001, 0.002, boundary="zero")
    description = str(source)
    assert "ExponentialColumnSource Properties:" in description
    assert "mu_a: 500 1/meters" in description
    assert "xp: 0.001 meters" in description
    assert "yp: 0.002 meters" in description
    assert "boundary: zero" in description


@pytest.mark.parametrize("z", [0.0005, 0.002])
def test_volume_adiabatic_continuous_is_even_in_z(z):
    """Above the surface the adiabatic solution is T(-z) (C&J 10.10)."""
    source = grheat.ExponentialVolumeSource(1000, boundary="adiabatic")
    t = 0.01
    assert source.continuous(-z, t) == pytest.approx(source.continuous(z, t), rel=1e-12)
    expected, _ = scipy.integrate.quad(lambda s: source.instantaneous(-z, s), 0, t, limit=200)
    assert source.continuous(-z, t) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("boundary", ["infinite", "adiabatic", "zero"])
@pytest.mark.parametrize("tp", [0.0, 0.5])
def test_volume_instantaneous_at_source_time_is_limit(boundary, tp):
    """At t = tp the surface value equals the limit t -> tp+ and does not depend on tp."""
    source = grheat.ExponentialVolumeSource(1000, tp=tp, boundary=boundary)
    at_tp = source.instantaneous(0.0, tp)
    just_after = source.instantaneous(0.0, tp + 1e-12)
    assert at_tp == pytest.approx(just_after, rel=1e-5, abs=1e-15)


def test_volume_instantaneous_at_source_time_inside_medium():
    """At t = tp the temperature is the deposited heat mu_a exp(-mu_a z) / (rho c)."""
    mu_a = 1000
    for boundary in ["infinite", "adiabatic", "zero"]:
        source = grheat.ExponentialVolumeSource(mu_a, tp=0.5, boundary=boundary)
        expected = mu_a * np.exp(-mu_a * 0.001) / source.capacity
        assert source.instantaneous(0.001, 0.5) == pytest.approx(expected, rel=1e-12)
