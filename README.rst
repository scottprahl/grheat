.. |test-badge| image:: https://github.com/scottprahl/grheat/actions/workflows/test.yaml/badge.svg
   :target: https://github.com/scottprahl/grheat/actions/workflows/test.yaml
   :alt: Testing

.. |coverage-badge| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/scottprahl/grheat/badges/coverage.json
   :target: https://github.com/scottprahl/grheat/actions/workflows/test.yaml
   :alt: Coverage

.. |pypi-badge| image:: https://img.shields.io/pypi/v/grheat?color=4c1
   :target: https://pypi.org/project/grheat/
   :alt: PyPI

.. |pyversions-badge| image:: https://img.shields.io/pypi/pyversions/grheat?color=4c1
   :target: https://pypi.org/project/grheat/
   :alt: Python versions

.. |conda-badge| image:: https://img.shields.io/conda/vn/conda-forge/grheat?label=conda&color=4c1
   :target: https://github.com/conda-forge/grheat-feedstock
   :alt: Conda

.. |downloads-badge| image:: https://img.shields.io/pypi/dm/grheat?color=4c1
   :target: https://pypi.org/project/grheat/
   :alt: Downloads

.. |license-badge| image:: https://img.shields.io/github/license/scottprahl/grheat?color=4c1
   :target: https://github.com/scottprahl/grheat/blob/main/LICENSE.txt
   :alt: License

.. |readthedocs-badge| image:: https://readthedocs.org/projects/grheat/badge
   :target: https://grheat.readthedocs.io
   :alt: Docs

.. |doi-badge| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.10030669-4c1
   :target: https://doi.org/10.5281/zenodo.10030669
   :alt: DOI

.. |lite-badge| image:: https://img.shields.io/badge/try-JupyterLite-4c1.svg
   :target: https://scottprahl.github.io/grheat/
   :alt: Try JupyterLite


grheat
======

=================  =====================================================================
**Testing**        |test-badge| |coverage-badge|
**Package**        |pypi-badge| |conda-badge| |pyversions-badge| |downloads-badge|
**Documentation**  |readthedocs-badge| |doi-badge| |license-badge|
**Explore**        |lite-badge|
=================  =====================================================================

Green's Functions for the Heat Equation
---------------------------------------

``grheat`` implements analytic Green's function solutions of the heat equation::

    ∂T/∂t = 𝛼 ∇² T + q/(ρ c)

for a semi-infinite medium. It is a library of closed-form temperature-rise solutions, not a
grid-based PDE solver. 


Green's functions are especially useful for heat-transfer problems because they make the
structure of the solution explicit:

- the source geometry is encoded analytically
- time dependence can often be handled by convolution or finite pulse differences
- boundary conditions can be enforced exactly with image sources
- results are fast to evaluate and easy to compare against numerical simulations

The core classes correspond to canonical Green's-function source geometries:

- ``Point``: a point heat source at ``(xp, yp, zp)`` inside the medium
- ``Line``: an infinite x-directed line source passing through ``(yp, zp)``
- ``Plane``: an infinite xy-planar source at depth ``zp``
- ``ExponentialVolumeSource``: exponentially decaying volumetric heating caused by
  uniform surface illumination
- ``ExponentialColumnSource``: exponentially decaying volumetric heating caused by point
  illumination on the surface

Each class provides methods for common temporal source profiles:

- ``instantaneous(...)`` for impulsive deposition
- ``continuous(...)`` for sources that turn on and remain on
- ``pulsed(...)`` for finite-duration deposition

The medium occupies the half-space below the surface ``z = 0`` and surface boundary
conditions are handled analytically with the method of images. The supported boundary
conditions are:

- ``infinite``: no surface constraint
- ``adiabatic``: no heat flow across the surface, ``dT/dz = 0``
- ``zero``: the surface is held at ``T = 0``

The analytic solutions in ``grheat`` assume:

- a homogeneous, isotropic medium
- constant thermal properties
- a semi-infinite geometry
- idealized source geometries with exact Green's-function solutions
- methods return temperature rise, not absolute temperature.

If you need spatially varying properties, finite geometries, or arbitrary boundaries,
you will generally want a numerical PDE solver instead.

Full documentation, API reference, and example notebooks are available at
``grheat.readthedocs.io``:

    |readthedocs-badge|

Installation
------------

Install with ``pip``:

.. code-block:: bash

    pip install grheat

Or with ``conda``:

.. code-block:: bash

    conda install -c conda-forge grheat

``grheat`` itself needs only ``numpy`` and ``scipy``.  The examples below and the
notebooks plot with ``matplotlib``, which you install separately (``pip install matplotlib``).

If you want to run the notebooks in the browser with no local installation, use the
JupyterLite deployment on GitHub Pages:

    |lite-badge|

Examples
---------

Point Source
~~~~~~~~~~~~

Surface temperature from a 1 s pulsed point source at 0.1 mm depth (adiabatic boundary).

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt
    import grheat

    xp, yp, zp = 0, 0, 0.0001          # source position [m]
    arr = np.linspace(-1, 1, 100) * 0.001
    X, Y = np.meshgrid(arr, arr)

    point = grheat.Point(xp, yp, zp, tp=0, boundary="adiabatic")
    T = point.pulsed(X, Y, 0, t=1.1, t_pulse=1)

    plt.pcolormesh(X * 1e6, Y * 1e6, T)
    plt.colorbar(label="Temperature increase (°C)")
    plt.xlabel("X position on surface (µm)")
    plt.ylabel("Y position on surface (µm)")
    plt.gca().set_aspect(1)
    plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/grheat/main/docs/images/point.svg
   :alt: Pulsed point source surface temperature

Line Source
~~~~~~~~~~~

Depth profile of an instantaneous line source spreading over time.

.. code-block:: python

    yp, zp = 0, 0.0005  # source position [m]
    z = np.linspace(-0.001, 0.002, 100)

    line = grheat.Line(yp, zp, tp=0)

    for t in [0.2, 0.5, 1.0]:
        T = line.instantaneous(0, z, t)
        plt.plot(z * 1000, T, label="t = %.1f s" % t)

    plt.axvline(zp * 1000, color="black")
    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title("Instantaneous 1 J/m line source at depth 0.5 mm")
    plt.legend()
    plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/grheat/main/docs/images/line.svg
   :alt: Instantaneous line source depth profile

Plane Source
~~~~~~~~~~~~

Depth profile of an instantaneous planar source diffusing into the medium.

.. code-block:: python

    zp = 0.0005  # source depth [m]
    z = np.linspace(-0.001, 0.002, 100)

    plane = grheat.Plane(zp, tp=0)

    for t in [0.2, 0.5, 1.0]:
        T = plane.instantaneous(z, t)
        plt.plot(z * 1000, T, label="t = %.1f s" % t)

    plt.axvline(zp * 1000, color="black")
    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title("Instantaneous 1 J/m² plane source at z = 0.5 mm")
    plt.legend()
    plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/grheat/main/docs/images/plane.svg
   :alt: Instantaneous plane source depth profile

Exponential Volume Source
~~~~~~~~~~~~~~~~~~~~~~~~~

Instantaneous exponential heating that diffuses over time — the signature
exponential-decay-then-diffuse pattern.

.. code-block:: python

    mu_a = 1 * 1000  # absorption coefficient [1/m]
    medium = grheat.ExponentialVolumeSource(mu_a)
    z = np.linspace(-0.0015, 0.006, 401)

    for t, label in [(0, "0 ms"), (0.01, "10 ms"), (0.1, "100 ms"), (1, "1000 ms")]:
        T = medium.instantaneous(z, t) * 1e6
        plt.plot(z * 1000, T, label="t = " + label)

    plt.xlabel("Depth (mm)")
    plt.ylabel("Temperature increase (°C)")
    plt.title(r"Instantaneous 1 J/mm² radiant exposure, $\mu_a$ = 1.00 mm⁻¹")
    plt.legend()
    plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/grheat/main/docs/images/exponential_volume_source.svg
   :alt: Exponential volume source depth profile

Exponential Column Source
~~~~~~~~~~~~~~~~~~~~~~~~~

Boundary-condition comparison for continuous column-source heating — all three
boundary conditions in a single plot. The temperature is evaluated 0.1 mm from the
column axis, because on the axis itself the continuous solution is infinite.

.. code-block:: python

    mu_a = 1 * 1000  # absorption coefficient [1/m]
    z = np.linspace(-0.002, 0.004, 601)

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
    plt.show()

.. image:: https://raw.githubusercontent.com/scottprahl/grheat/main/docs/images/exponential_column_source.svg
   :alt: Exponential column source boundary condition comparison

Citation
--------

If you use ``grheat`` in academic, instructional, or applied technical work, please cite it.
The DOI below, `10.5281/zenodo.10030669 <https://doi.org/10.5281/zenodo.10030669>`_, is the
Zenodo *concept* DOI: it always resolves to the latest release.  To cite the specific version
you used, open that link, pick your version from the list of versions on the Zenodo page, and
cite the DOI shown for that release instead.

Prahl, S. (2026). *grheat: a python module for heat transfer Green's functions* (Version 0.6.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.10030669

BibTeX:

.. code-block:: bibtex

    @software{prahl_grheat_2026,
      author  = {Scott Prahl},
      title   = {{grheat}: a python module for heat transfer {G}reen's functions},
      url     = {https://github.com/scottprahl/grheat},
      doi     = {10.5281/zenodo.10030669},
      year    = {2026},
      version = {0.6.0},
      publisher = {Zenodo}
    }

References
----------

The implementations are based on standard heat-conduction results, especially:

- Carslaw, H. S., and Jaeger, J. C., *Conduction of Heat in Solids*, (1959).
- Prahl, Scott A., "Charts to rapidly estimate temperature following laser irradiation,"
  Proc. SPIE 2391 (1995)


License
-------

``grheat`` is licensed under the terms of the MIT license.
