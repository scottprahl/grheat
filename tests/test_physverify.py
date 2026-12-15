"""Independent physics verification of grheat (physverify-style checks).

These tests run locally only (``make physverify-test``); pytest's default options and CI skip them.

Every reference below is written from Carslaw & Jaeger, *Conduction of Heat in Solids*, 2nd ed. (1959),
read from the scanned book (docs/carslaw59 - Conduction of Heat in Solids.pdf), and NOT from grheat code:

* C&J 10.2(2), p. 256: instantaneous point source,  v = Q/(8 (pi kappa t)^1.5) exp(-r^2/(4 kappa t))
* C&J 10.2(3), p. 256: total heat of that source is Q rho c, so a heat H [J] means Q = H/(rho c)
* C&J 10.2(5), p. 256: a distributed initial heat release is the volume integral of 10.2(2)
* C&J 10.3(1), p. 258: instantaneous line source, v = Q/(4 pi kappa t) exp(-r^2/(4 kappa t)),
  heat Q rho c per m
* C&J 10.3(4), p. 259: instantaneous plane source, v = Q/(2 sqrt(pi kappa t)) exp(-x^2/(4 kappa t)),
  heat Q rho c per m^2
* C&J 10.4(2), p. 261: continuous point source, v = q/(4 pi kappa r) erfc(r/sqrt(4 kappa t)),
  q = power/(rho c)
* C&J 10.4(5), p. 261: continuous line source, v = -q/(4 pi kappa) Ei(-r^2/(4 kappa t)),
  and -Ei(-u) = E1(u)
* C&J 10.4(1), p. 261: a continuous source is the time integral of the instantaneous one (Duhamel)
* C&J 10.10, p. 273: method of images; an image source gives no flow across the plane, an image sink
  gives zero temperature there.

Checks that do not need any formula at all: the heat equation residual (C&J 10.2(1)), the boundary
conditions, and conservation of heat (C&J 10.2(3)).

Non-water thermal properties are used on purpose, so that a property that is silently replaced by the
water default, or a swapped diffusivity/capacity, shows up.

ExponentialColumnSource is checked against the depth integral of C&J 10.2(2) done here by quadrature
(not against its own closed form), and its continuous solution against the C&J 10.4(1) time integral.
"""

# pylint: disable=missing-function-docstring
import numpy as np
import pytest
import scipy.special
from physverify import check_order
from scipy.integrate import dblquad, quad

import grheat

KAPPA = 2.0e-7  # m^2/s   (not water)
RHOC = 3.0e6  # J/(K m^3) (not water)
BOUNDARIES = ["infinite", "adiabatic", "zero"]
SIGN = {"infinite": 0, "adiabatic": +1, "zero": -1}  # image weight, C&J 10.10


# ---------------------------------------------------------------- references from C&J (no grheat code)


def ref_point_inst(x, y, z, xp, yp, zp, t, H=1.0, bc="infinite"):
    """C&J 10.2(2) with Q = H/(rho c), plus image at -zp per C&J 10.10."""
    Q = H / RHOC

    def v(zs):
        r2 = (x - xp) ** 2 + (y - yp) ** 2 + (z - zs) ** 2
        return Q / (8 * (np.pi * KAPPA * t) ** 1.5) * np.exp(-r2 / (4 * KAPPA * t))

    return v(zp) + SIGN[bc] * v(-zp)


def ref_line_inst(y, z, yp, zp, t, H=1.0, bc="infinite"):
    """C&J 10.3(1), heat H per metre of line."""
    Q = H / RHOC

    def v(zs):
        r2 = (y - yp) ** 2 + (z - zs) ** 2
        return Q / (4 * np.pi * KAPPA * t) * np.exp(-r2 / (4 * KAPPA * t))

    return v(zp) + SIGN[bc] * v(-zp)


def ref_plane_inst(z, zp, t, H=1.0, bc="infinite"):
    """C&J 10.3(4), heat H per square metre of plane."""
    Q = H / RHOC

    def v(zs):
        return Q / (2 * np.sqrt(np.pi * KAPPA * t)) * np.exp(-((z - zs) ** 2) / (4 * KAPPA * t))

    return v(zp) + SIGN[bc] * v(-zp)


def ref_point_cont(x, y, z, xp, yp, zp, t, P=1.0, bc="infinite"):
    """C&J 10.4(2) with q = P/(rho c)."""
    q = P / RHOC

    def v(zs):
        r = np.sqrt((x - xp) ** 2 + (y - yp) ** 2 + (z - zs) ** 2)
        return q / (4 * np.pi * KAPPA * r) * scipy.special.erfc(r / np.sqrt(4 * KAPPA * t))

    return v(zp) + SIGN[bc] * v(-zp)


def ref_line_cont(y, z, yp, zp, t, P=1.0, bc="infinite"):
    """C&J 10.4(5); -Ei(-u) = E1(u)."""
    q = P / RHOC

    def v(zs):
        r2 = (y - yp) ** 2 + (z - zs) ** 2
        return q / (4 * np.pi * KAPPA) * scipy.special.exp1(r2 / (4 * KAPPA * t))

    return v(zp) + SIGN[bc] * v(-zp)


def duhamel(inst, t):
    """C&J 10.4(1): continuous unit-power source = integral over t' in (0, t) of the unit-heat source."""
    return quad(inst, 0, t, limit=200, epsabs=0, epsrel=1e-11)[0]


def ref_expvol_inst(z, mu, t, bc="infinite"):
    """C&J 10.2(5) reduced to 1-D with the C&J 10.3(4) kernel: heat mu exp(-mu z') per m^3, z' > 0."""
    L = np.sqrt(4 * KAPPA * t)

    def f(zs):
        return mu * np.exp(-mu * zs) * ref_plane_inst(z, zs, t, bc=bc)

    top = max(z, 0) + 40 * L + 40 / mu
    pts = [p for p in (z,) if 0 < p < top]
    return quad(f, 0, top, points=pts or None, limit=400, epsabs=0, epsrel=1e-11)[0]


def ref_column_inst(x, y, z, mu, t, bc="infinite"):
    """C&J 10.2(5): 1 J deposited along the z-axis with density mu exp(-mu z'), point kernel 10.2(2)."""
    L = np.sqrt(4 * KAPPA * t)

    def f(zs):
        return mu * np.exp(-mu * zs) * ref_point_inst(x, y, z, 0, 0, zs, t, bc=bc)

    if (x * x + y * y) / (4 * KAPPA * t) > 700:  # lateral factor underflows: the answer is 0
        return 0.0
    top = max(z, 0) + 40 * L + 40 / mu
    # break at z and at a few diffusion lengths from the surface, where narrow peaks sit at early times
    pts = sorted({p for p in (z, L, 4 * L, 16 * L, z + 4 * L) if 0 < p < top})
    # absolute tolerance far below the peak value mu/(rho c (4 pi kappa t)^1.5), so a zero answer
    # (zero boundary at z = 0) does not force quad to its subdivision limit
    peak = mu / (RHOC * (4 * np.pi * KAPPA * t) ** 1.5)
    return quad(f, 0, top, points=pts or None, limit=400, epsabs=1e-14 * peak, epsrel=1e-11)[0]


def props(boundary):
    return {"diffusivity": KAPPA, "capacity": RHOC, "boundary": boundary}


# ---------------------------------------------------------------- 1. closed forms against C&J


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_point_instantaneous_matches_cj_10_2_2(bc):
    src = grheat.Point(1e-4, -2e-4, 3e-4, tp=0.2, **props(bc))
    x, y, z = np.array([0.0, 1e-4, 5e-4]), np.array([0.0, 0.0, 2e-4]), np.array([0.0, 2e-4, 1e-3])
    for t in (0.3, 1.0, 5.0):
        ref = ref_point_inst(x, y, z, 1e-4, -2e-4, 3e-4, t - 0.2, bc=bc)
        np.testing.assert_allclose(src.instantaneous(x, y, z, t), ref, rtol=1e-12, atol=1e-14 * ref.max())


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_line_instantaneous_matches_cj_10_3_1(bc):
    src = grheat.Line(1e-4, 3e-4, tp=0.2, **props(bc))
    y, z = np.array([0.0, 2e-4, -3e-4]), np.array([0.0, 1e-4, 7e-4])
    for t in (0.3, 1.0, 5.0):
        ref = ref_line_inst(y, z, 1e-4, 3e-4, t - 0.2, bc=bc)
        np.testing.assert_allclose(src.instantaneous(y, z, t), ref, rtol=1e-12, atol=1e-14 * ref.max())


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_plane_instantaneous_matches_cj_10_3_4(bc):
    src = grheat.Plane(3e-4, tp=0.2, **props(bc))
    z = np.array([0.0, 1e-4, 3e-4, 1e-3])
    for t in (0.3, 1.0, 5.0):
        ref = ref_plane_inst(z, 3e-4, t - 0.2, bc=bc)
        np.testing.assert_allclose(src.instantaneous(z, t), ref, rtol=1e-12, atol=1e-14 * ref.max())


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_point_continuous_matches_cj_10_4_2(bc):
    src = grheat.Point(0, 0, 3e-4, **props(bc))
    x, y, z = np.array([1e-4, 2e-4]), np.array([0.0, 1e-4]), np.array([0.0, 6e-4])
    for t in (0.1, 1.0, 10.0):
        ref = ref_point_cont(x, y, z, 0, 0, 3e-4, t, bc=bc)
        np.testing.assert_allclose(src.continuous(x, y, z, t), ref, rtol=1e-12)


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_line_continuous_matches_cj_10_4_5(bc):
    src = grheat.Line(0, 3e-4, **props(bc))
    y, z = np.array([1e-4, 2e-4]), np.array([0.0, 6e-4])
    for t in (0.1, 1.0, 10.0):
        ref = ref_line_cont(y, z, 0, 3e-4, t, bc=bc)
        np.testing.assert_allclose(src.continuous(y, z, t), ref, rtol=1e-11)


# ---------------------------------------------------------------- 2. Duhamel: continuous = time integral


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_plane_continuous_is_duhamel_integral(bc):
    src = grheat.Plane(3e-4, **props(bc))
    for z in (0.0, 1e-4, 3e-4, 1e-3):
        for t in (0.1, 2.0):
            ref = duhamel(lambda s, z=z: ref_plane_inst(z, 3e-4, s, bc=bc) if s > 0 else 0.0, t)
            assert src.continuous(z, t) == pytest.approx(ref, rel=1e-8)


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_point_continuous_is_duhamel_integral(bc):
    src = grheat.Point(0, 0, 3e-4, **props(bc))
    for x, z in ((1e-4, 0.0), (0.0, 6e-4)):
        t = 1.0
        ref = duhamel(lambda s, x=x, z=z: ref_point_inst(x, 0, z, 0, 0, 3e-4, s, bc=bc) if s > 0 else 0.0, t)
        assert src.continuous(x, 0, z, t) == pytest.approx(ref, rel=1e-8)


# ---------------------------------------------------------------- 3. exponential volume source


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_expvol_instantaneous_matches_quadrature(bc):
    mu = 2000.0
    src = grheat.ExponentialVolumeSource(mu, **props(bc))
    for z in (0.0, 2e-4, 1e-3, -3e-4 if bc == "infinite" else 5e-3):
        for t in (0.01, 0.5, 5.0):
            ref = ref_expvol_inst(z, mu, t, bc=bc)
            assert src.instantaneous(z, t) == pytest.approx(ref, rel=1e-8, abs=1e-14)


def test_expvol_initial_condition():
    """C&J 10.2(5) at t -> 0: the temperature is the deposited heat density mu exp(-mu z)/(rho c)."""
    mu = 2000.0
    src = grheat.ExponentialVolumeSource(mu, diffusivity=KAPPA, capacity=RHOC)
    z = np.array([1e-4, 5e-4, 2e-3])
    np.testing.assert_allclose(src.instantaneous(z, 1e-9), mu * np.exp(-mu * z) / RHOC, rtol=1e-3)


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_expvol_continuous_is_duhamel_integral(bc):
    mu = 2000.0
    src = grheat.ExponentialVolumeSource(mu, **props(bc))
    for z in (0.0, 3e-4, 2e-3):
        t = 1.0
        ref = duhamel(lambda s, z=z: ref_expvol_inst(z, mu, s, bc=bc) if s > 0 else 0.0, t)
        assert src.continuous(z, t) == pytest.approx(ref, rel=1e-7, abs=1e-14)


# ---------------------------------------------------------------- 4. heat equation residual, C&J 10.2(1)


def _residual_errors(T, coords, t, kappa, hs, ndim):
    """Central-difference residual (dT/dt - kappa lap T)/|dT/dt| at step h*L (space), h*t (time).

    For an exact solution this is the stencil truncation error, so it must fall as h^2.
    """
    L = np.sqrt(kappa * t)
    errs = []
    for h in hs:
        dx, dt = h * L, h * t * 0.5
        dTdt = (T(coords, t + dt) - T(coords, t - dt)) / (2 * dt)
        lap = 0.0
        for i in range(ndim):
            e = np.zeros(ndim)
            e[i] = dx
            lap += (T(coords + e, t) - 2 * T(coords, t) + T(coords - e, t)) / dx**2
        errs.append((dTdt - kappa * lap) / abs(dTdt))
    return errs


HS = [0.08, 0.04, 0.02, 0.01]


@pytest.mark.parametrize("bc", BOUNDARIES)
@pytest.mark.parametrize("kind", ["inst", "cont"])
def test_point_satisfies_heat_equation(bc, kind):
    src = grheat.Point(0, 0, 3e-4, **props(bc))
    f = src.instantaneous if kind == "inst" else src.continuous

    def T(c, t):
        return f(c[0], c[1], c[2], t)

    errs = _residual_errors(T, np.array([2e-4, 1e-4, 6e-4]), 0.5, KAPPA, HS, 3)
    r = check_order(HS, errs, expected=2)
    assert r.status == "PASS", r.message


@pytest.mark.parametrize("bc", BOUNDARIES)
@pytest.mark.parametrize("kind", ["inst", "cont"])
def test_line_satisfies_heat_equation(bc, kind):
    src = grheat.Line(0, 3e-4, **props(bc))
    f = src.instantaneous if kind == "inst" else src.continuous

    def T(c, t):
        return f(c[0], c[1], t)

    errs = _residual_errors(T, np.array([2e-4, 6e-4]), 0.5, KAPPA, HS, 2)
    r = check_order(HS, errs, expected=2)
    assert r.status == "PASS", r.message


@pytest.mark.parametrize("bc", BOUNDARIES)
@pytest.mark.parametrize("cls", ["plane", "expvol"])
@pytest.mark.parametrize("kind", ["inst", "cont"])
def test_1d_sources_satisfy_heat_equation(bc, cls, kind):
    """Plane: checked off the source (z != zp). Volume source: continuous adds mu e^{-mu z}/(rho c)."""
    if cls == "plane":
        src = grheat.Plane(3e-4, **props(bc))
        z0, q = 6e-4, 0.0
    else:
        mu = 2000.0
        src = grheat.ExponentialVolumeSource(mu, **props(bc))
        z0 = 4e-4
        q = mu * np.exp(-mu * z0) / RHOC if kind == "cont" else 0.0
    f = src.instantaneous if kind == "inst" else src.continuous
    t = 0.5
    L = np.sqrt(KAPPA * t)
    errs = []
    for h in HS:
        dz, dt = h * L, h * t * 0.5
        dTdt = (f(z0, t + dt) - f(z0, t - dt)) / (2 * dt)
        lap = (f(z0 + dz, t) - 2 * f(z0, t) + f(z0 - dz, t)) / dz**2
        errs.append((dTdt - KAPPA * lap - q) / abs(dTdt))
    r = check_order(HS, errs, expected=2)
    assert r.status == "PASS", r.message


# ---------------------------------------------------------------- 5. boundary conditions at z = 0


def _surface_cases():
    mu = 2000.0
    for bc in ("adiabatic", "zero"):
        p = grheat.Point(0, 0, 3e-4, **props(bc))
        ln = grheat.Line(0, 3e-4, **props(bc))
        pl = grheat.Plane(3e-4, **props(bc))
        ev = grheat.ExponentialVolumeSource(mu, **props(bc))
        yield bc, "point-inst", lambda z, p=p: p.instantaneous(1e-4, 0, z, 0.5)
        yield bc, "point-cont", lambda z, p=p: p.continuous(1e-4, 0, z, 0.5)
        yield bc, "line-inst", lambda z, ln=ln: ln.instantaneous(1e-4, z, 0.5)
        yield bc, "line-cont", lambda z, ln=ln: ln.continuous(1e-4, z, 0.5)
        yield bc, "plane-inst", lambda z, pl=pl: pl.instantaneous(z, 0.5)
        yield bc, "plane-cont", lambda z, pl=pl: pl.continuous(z, 0.5)
        yield bc, "expvol-inst", lambda z, ev=ev: ev.instantaneous(z, 0.5)
        yield bc, "expvol-cont", lambda z, ev=ev: ev.continuous(z, 0.5)


SURFACE = list(_surface_cases())


@pytest.mark.parametrize("bc,name,T", SURFACE, ids=[f"{b}-{n}" for b, n, _ in SURFACE])
def test_surface_boundary_condition(bc, name, T):
    L = np.sqrt(KAPPA * 0.5)
    scale = max(abs(T(1e-4)), abs(T(3e-4)))
    if bc == "zero":
        assert abs(T(0.0)) <= 1e-12 * scale, name
    else:
        # one-sided difference: (T(h)-T(0))/h = T'(0) + O(h). Zero flux means the quotient -> 0 at order 1;
        # a non-zero flux would leave a plateau and FAIL.
        hs = [0.04, 0.02, 0.01, 0.005]
        errs = [(T(h * L) - T(0.0)) / (h * L) * L / scale for h in hs]
        r = check_order(hs, errs, expected=1)
        assert r.status == "PASS", f"{name}: {r.message}"


# ---------------------------------------------------------------- 6. conservation of heat, C&J 10.2(3)


def _zint(f, lo, t, zp=3e-4):
    """Integrate over depth with finite bounds (quad on an infinite interval can miss a narrow peak)."""
    w = 40 * np.sqrt(KAPPA * t) + 0.02
    a = zp - w if lo == -np.inf else lo
    return quad(f, a, zp + w, points=[zp], limit=1000, epsabs=0, epsrel=1e-11)[0]


@pytest.mark.parametrize("bc", ["infinite", "adiabatic"])
def test_plane_and_expvol_conserve_heat(bc):
    """Heat in the medium = 1 J/m^2 after an impulse, = P t after a continuous source (no surface loss)."""
    lo = -np.inf if bc == "infinite" else 0.0
    pl = grheat.Plane(3e-4, **props(bc))
    ev = grheat.ExponentialVolumeSource(2000.0, **props(bc))
    t = 2.0
    for f, expect in (
        (lambda z: pl.instantaneous(z, t), 1.0),
        (lambda z: pl.continuous(z, t), t),
        (lambda z: ev.instantaneous(z, t), 1.0),
        (lambda z: ev.continuous(z, t), t),
    ):
        E = RHOC * _zint(f, lo, t)
        assert E == pytest.approx(expect, rel=1e-7)


def test_zero_boundary_loses_heat():
    pl = grheat.Plane(3e-4, **props("zero"))
    E = [RHOC * _zint(lambda z, t=t: pl.instantaneous(z, t), 0.0, t) for t in (0.1, 1.0, 10.0)]
    assert 1.0 > E[0] > E[1] > E[2] > 0


@pytest.mark.parametrize("bc", ["infinite", "adiabatic"])
def test_point_conserves_heat(bc):
    src = grheat.Point(0, 0, 3e-4, **props(bc))
    t = 1.0
    w = 30 * np.sqrt(KAPPA * t)
    zlo = 3e-4 - w if bc == "infinite" else 0.0
    E = (
        RHOC
        * dblquad(
            lambda z, rho: 2 * np.pi * rho * src.instantaneous(rho, 0, z, t),
            0,
            w,
            zlo,
            3e-4 + w,
            epsrel=1e-11,
        )[0]
    )
    assert E == pytest.approx(1.0, rel=1e-7)


# ---------------------------------------------------------------- 7. pulsed -> instantaneous (order 1)


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_pulsed_converges_to_instantaneous_at_order_1(bc):
    """A 1 J pulse of length tau is the average of the impulse response over the pulse, error O(tau)."""
    src = grheat.Plane(3e-4, **props(bc))
    pt = grheat.Point(0, 0, 3e-4, **props(bc))
    t = 1.0
    taus = [0.08, 0.04, 0.02, 0.01]
    for f_pulse, f_inst in (
        (lambda tau: src.pulsed(5e-4, t, tau), ref_plane_inst(5e-4, 3e-4, t, bc=bc)),
        (lambda tau: pt.pulsed(1e-4, 0, 5e-4, t, tau), ref_point_inst(1e-4, 0, 5e-4, 0, 0, 3e-4, t, bc=bc)),
    ):
        errs = [(f_pulse(tau) - f_inst) / f_inst for tau in taus]
        r = check_order(taus, errs, expected=1)
        assert r.status == "PASS", r.message


def test_pulsed_deposits_full_energy():
    src = grheat.Plane(3e-4, **props("adiabatic"))
    E = RHOC * _zint(lambda z: src.pulsed(z, 3.0, 0.5), 0.0, 3.0)
    assert E == pytest.approx(1.0, rel=1e-7)


# ---------------------------------------------------------------- 8. exponential column source

COLUMN_POINTS = ((0.0, 0.0), (1e-4, 0.0), (1e-4, 5e-4), (3e-4, 2e-4))  # (x, z), y = 0


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_column_instantaneous_matches_depth_integral(bc):
    mu = 2000.0
    src = grheat.ExponentialColumnSource(mu, 0, 0, **props(bc))
    for x, z in COLUMN_POINTS:
        for t in (0.05, 1.0, 20.0):
            ref = ref_column_inst(x, 0, z, mu, t, bc=bc)
            assert src.instantaneous(x, 0, z, t) == pytest.approx(ref, rel=1e-8, abs=1e-30)


@pytest.mark.parametrize("bc", BOUNDARIES)
def test_column_continuous_is_duhamel_integral(bc):
    """Off the axis, continuous 1 W = time integral of the 1 J reference (C&J 10.4(1))."""
    mu = 2000.0
    src = grheat.ExponentialColumnSource(mu, 0, 0, **props(bc))
    for x, z in ((1e-4, 0.0), (1e-4, 5e-4), (3e-4, 2e-4)):
        t = 1.0
        ref = duhamel(lambda s, x=x, z=z: ref_column_inst(x, 0, z, mu, s, bc=bc) if s > 0 else 0.0, t)
        assert src.continuous(x, 0, z, t) == pytest.approx(ref, rel=1e-7, abs=1e-14)


def test_column_conserves_heat():
    """1 J deposited, adiabatic surface: the heat in the half-space must stay 1 J (C&J 10.2(3))."""
    src = grheat.ExponentialColumnSource(2000.0, 0, 0, **props("adiabatic"))
    t = 1.0
    w = 30 * np.sqrt(KAPPA * t)
    E = (
        RHOC
        * dblquad(
            lambda z, rho: 2 * np.pi * rho * src.instantaneous(rho, 0, z, t), 0, w, 0, w + 0.02, epsrel=1e-10
        )[0]
    )
    assert E == pytest.approx(1.0, rel=1e-7)


def test_column_pulse_deposits_full_energy():
    """After a 1 J pulse ends, the heat in the half-space is 1 J (adiabatic surface)."""
    src = grheat.ExponentialColumnSource(2000.0, 0, 0, **props("adiabatic"))
    t, t_pulse = 1.0, 0.25
    w = 30 * np.sqrt(KAPPA * t)
    # tensor Gauss-Legendre grid, one vectorized call (the integrand is smooth once the pulse has ended)
    xr, wr = np.polynomial.legendre.leggauss(160)
    rho, wrho = (xr + 1) * w / 2, wr * w / 2
    z, wz = (xr + 1) * w / 2, wr * w / 2
    R_, Z_ = np.meshgrid(rho, z)
    T = src.pulsed(R_, 0 * R_, Z_, t, t_pulse)
    E = RHOC * np.einsum("i,j,ij->", wz, 2 * np.pi * rho * wrho, T)
    assert E == pytest.approx(1.0, rel=1e-5)


@pytest.mark.parametrize("bc", BOUNDARIES)
@pytest.mark.parametrize("kind", ["inst", "cont"])
def test_column_satisfies_heat_equation(bc, kind):
    """Off the column axis there is no source, so the heat equation holds (order-2 residual)."""
    src = grheat.ExponentialColumnSource(2000.0, 0, 0, **props(bc))
    f = src.instantaneous if kind == "inst" else src.continuous

    def T(c, t):
        return f(c[0], c[1], c[2], t)

    errs = _residual_errors(T, np.array([2e-4, 1e-4, 6e-4]), 0.5, KAPPA, HS, 3)
    r = check_order(HS, errs, expected=2)
    assert r.status == "PASS", r.message


@pytest.mark.parametrize("kind", ["inst", "cont"])
def test_column_boundary_conditions(kind):
    t, L = 0.5, np.sqrt(KAPPA * 0.5)
    z_src = grheat.ExponentialColumnSource(2000.0, 0, 0, **props("zero"))
    a_src = grheat.ExponentialColumnSource(2000.0, 0, 0, **props("adiabatic"))
    fz = z_src.instantaneous if kind == "inst" else z_src.continuous
    fa = a_src.instantaneous if kind == "inst" else a_src.continuous
    scale = abs(fz(1e-4, 0, 3e-4, t))
    assert abs(fz(1e-4, 0, 0.0, t)) <= 1e-12 * scale
    hs = [0.04, 0.02, 0.01, 0.005]
    scale = abs(fa(1e-4, 0, 3e-4, t))
    errs = [(fa(1e-4, 0, h * L, t) - fa(1e-4, 0, 0.0, t)) / (h * L) * L / scale for h in hs]
    r = check_order(hs, errs, expected=1)
    assert r.status == "PASS", r.message


def test_column_meshgrid_and_time_array_shapes():
    src = grheat.ExponentialColumnSource(2000.0, 0, 0, **props("infinite"))
    X, Y = np.meshgrid(np.linspace(-1e-3, 1e-3, 5), np.linspace(-1e-3, 1e-3, 4))
    Z = np.full_like(X, 2e-4)
    for f in (src.instantaneous, src.continuous):
        T = f(X, Y, Z, 1.0)
        assert T.shape == X.shape
        assert T[1, 2] == pytest.approx(f(X[1, 2], Y[1, 2], Z[1, 2], 1.0), rel=1e-12)
    t = np.array([0.0, 0.5, 1.0])
    assert src.instantaneous(1e-4, 0, 2e-4, t).shape == (3,)
    assert src.continuous(1e-4, 0, 2e-4, t)[0] == 0
