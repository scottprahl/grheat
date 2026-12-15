"""Generate representative SVG images for the README."""

import os

import numpy as np
import matplotlib.pyplot as plt

import grheat

_DIR = os.path.dirname(os.path.abspath(__file__))


def make_point():
    """2D surface heatmap of a pulsed point source."""
    xp, yp, zp = 0, 0, 0.0001  # source position [m]
    arr = np.linspace(-1, 1, 100) * 0.001
    X, Y = np.meshgrid(arr, arr)

    point = grheat.Point(xp, yp, zp, tp=0, boundary="adiabatic")
    T = point.pulsed(X, Y, 0, t=1.1, t_pulse=1)

    plt.figure(figsize=(7, 4.5))
    plt.pcolormesh(X * 1e6, Y * 1e6, T)
    plt.colorbar(label="Temperature increase (°C)")
    plt.xlabel("X position on surface (µm)")
    plt.ylabel("Y position on surface (µm)")
    plt.title("Pulsed point source — surface temperature")
    plt.gca().set_aspect(1)
    plt.savefig(os.path.join(_DIR, "point.svg"), format="svg", bbox_inches="tight")
    plt.close()


def make_line():
    """Depth profile of an instantaneous line source at several times."""
    yp, zp = 0, 0.0005  # source position [m]
    z = np.linspace(-0.001, 0.002, 100)

    line = grheat.Line(yp, zp, tp=0)

    plt.figure(figsize=(7, 4.5))
    for t in [0.2, 0.5, 1.0]:
        T = line.instantaneous(0, z, t)
        plt.plot(z * 1000, T, label="t = %.1f s" % t)

    plt.axvline(zp * 1000, color="black")
    plt.text(zp * 1000, 0, " source", rotation=90, va="bottom")
    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title("Instantaneous 1 J/m line source at depth %.1f mm" % (zp * 1000))
    plt.legend()
    plt.savefig(os.path.join(_DIR, "line.svg"), format="svg", bbox_inches="tight")
    plt.close()


def make_plane():
    """Depth profile of an instantaneous plane source at several times."""
    zp = 0.0005  # source depth [m]
    z = np.linspace(-0.001, 0.002, 100)

    plane = grheat.Plane(zp, tp=0)

    plt.figure(figsize=(7, 4.5))
    for t in [0.2, 0.5, 1.0]:
        T = plane.instantaneous(z, t)
        plt.plot(z * 1000, T, label="t = %.1f s" % t)

    plt.axvline(zp * 1000, color="black")
    plt.text(zp * 1000, 0, " source", rotation=90, va="bottom")
    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title("Instantaneous 1 J/m² plane source at z = %.1f mm" % (zp * 1000))
    plt.legend()
    plt.savefig(os.path.join(_DIR, "plane.svg"), format="svg", bbox_inches="tight")
    plt.close()


def make_exponential_volume_source():
    """Depth profile of instantaneous exponential volume heating at several times."""
    mu_a = 1 * 1000  # absorption coefficient [1/m]
    medium = grheat.ExponentialVolumeSource(mu_a)
    z = np.linspace(-0.0015, 0.006, 401)

    plt.figure(figsize=(7, 4.5))
    for t, label in [(0, "0 ms"), (0.01, "10 ms"), (0.1, "100 ms"), (1, "1000 ms")]:
        T = medium.instantaneous(z, t) * 1e6
        plt.plot(z * 1000, T, label="t = " + label)

    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title(r"Instantaneous 1 J/mm² radiant exposure, $\mu_a$ = 1.00 mm⁻¹")
    plt.legend()
    plt.savefig(
        os.path.join(_DIR, "exponential_volume_source.svg"),
        format="svg",
        bbox_inches="tight",
    )
    plt.close()


def make_exponential_column_source():
    """Boundary-condition comparison for continuous column-source heating."""
    mu_a = 1 * 1000  # absorption coefficient [1/m]
    z = np.linspace(-0.002, 0.004, 601)

    plt.figure(figsize=(7, 4.5))
    for boundary in ["infinite", "adiabatic", "zero"]:
        source = grheat.ExponentialColumnSource(mu_a, xp=0, yp=0, boundary=boundary)
        T = source.continuous(0.0001, 0, z, 1.0)
        plt.plot(z * 1000, T, label=boundary)

    plt.axvline(0, color="black", linestyle=":", linewidth=1)
    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title("Boundary conditions for continuous heating at t = 1 s, 0.1 mm off axis")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(
        os.path.join(_DIR, "exponential_column_source.svg"),
        format="svg",
        bbox_inches="tight",
    )
    plt.close()


if __name__ == "__main__":
    make_point()
    make_line()
    make_plane()
    make_exponential_volume_source()
    make_exponential_column_source()
    print("Done — 5 SVG files written to", _DIR)
