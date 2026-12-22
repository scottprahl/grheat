Changelog
=========

0.6.1 (unreleased)
------------------
Testing and tooling

* move the Makefile targets shared with other packages to ``common.mk``
* add ``make citation-check`` and remove the citation workflow; ``make citation`` before tagging now also dates the changelog
* add ``make html-check``, ``lite-check`` and ``wheel-test-X.Y``, rename ``twine-check`` to ``dist-check``, and run the checks in ``make rcheck`` in parallel
* publish to PyPI only from a tag, after testing the built wheel
* replace ``tests/test_all_notebooks.py`` with an MIT-licensed version and include it in the sdist
* fail the documentation build if a notebook contains an error
* use a line length of 120
* rename ``make physverify-test`` to ``make physverify``
* add ``make release-check``, which checks that the version is newer than every release
* test the notebooks in parallel
* write the changelog as valid GitHub Markdown, so that it can be pasted into a release
* add ``make update-notebooks``, which re-executes the notebooks and saves their outputs
* test on Linux for each push, and on Linux, macOS, and Windows before a release, with the same workflow files as other packages

0.6.0 (2026-12-15)
------------------
Fixes

* ``ExponentialColumnSource``: results were too small by about ``1e7`` (an extra division by the heat capacity and a doubled ``exp(-mu_a z)`` weight), ignored ``diffusivity`` and ``capacity``, and had a depth quadrature that did not converge (up to 20% error)
* ``ExponentialVolumeSource.continuous`` (and ``pulsed``) for ``z < 0``: the closed forms assume ``z >= 0``.  The ``zero`` boundary gave values hundreds of times too large and the ``adiabatic`` boundary gave negative temperatures; they now use ``T(z) = -T(-z)`` and ``T(z) = T(-z)``
* ``ExponentialVolumeSource.instantaneous`` at ``t = tp``: the image source was switched on by ``t > 0`` instead of ``t > tp``, so the surface value depended on ``tp``.  The surface value at ``t = tp`` is now the limit as ``t -> tp+`` (half the source for ``infinite``)
* docstring examples that did not run (undefined ``tp``, ``t_pulse`` and ``mua``) or printed wrong titles

Changes

* require Python >= 3.11; add Python 3.15
* ``ExponentialColumnSource.instantaneous`` is now closed form (lateral Gaussian times the ``ExponentialVolumeSource`` depth solution); ``continuous`` and ``pulsed`` integrate it in time
* deprecate ``ExponentialColumnSource(n_quad=...)`` and ``check_convergence``; both are now ignored
* drop ``matplotlib`` from the runtime dependencies; it was only used in docstring examples and notebooks (install it separately to run them)
* remove the unused internal helper ``_base.validate_positive_int``

Documentation

* cite the Zenodo concept DOI 10.5281/zenodo.10030669 (always the latest release) and explain how to cite a specific version
* document the sign typo in equations (16) and (17) of Prahl (1995)
* rerun all example notebooks against this release
* add docstring examples to ``ExponentialColumnSource``

Testing and tooling

* add ``tests/test_physverify.py``: checks against Carslaw & Jaeger, heat-equation residuals, boundary conditions and heat conservation; run locally with ``make physverify-test`` (not in CI)
* add ``tests/test_branch_coverage.py``: image sources of the instantaneous solutions, time arrays with several source times, the ``z < 0`` and deep cases of ``ExponentialVolumeSource.continuous``, and ``instantaneous`` at ``t = tp``
* add a coverage badge, ``make coverage``, and a CI coverage job (``fail_under = 100``)
* lint notebooks; add ``twine check`` and ``yamllint`` to ``make rcheck``
* the PyPI workflow fails if the release tag does not match ``__version__``; ``make citation`` sets ``CITATION.cff`` before tagging
* keep the GPL-licensed ``tests/test_all_notebooks.py`` out of the sdist
* update GitHub Actions to checkout, setup-python and upload-artifact v7 and setup-uv 10.4.2

0.5.1 (2026-03-14)
------------------
* get releases into sync again

0.5.0 (2026-03-14)
------------------
* rename absorber-based APIs and docs to ``ExponentialVolumeSource`` and ``ExponentialColumnSource``
* expand regression coverage, convert the suite to ``pytest``, and keep the example notebooks runnable
* modernize packaging and automation with ``pyproject.toml``
* improve GitHub Actions
* JupyterLite support
* improve the README, docstrings, badges, and example notebooks across the project
* add ``__str__`` summaries
* centralize default water properties
* tighten input validation for pulse durations and source parameters

0.2.1 (2023-10-21)
------------------
* get zenodo and readthedocs working

0.2.0 (2023-10-21)
------------------
* Initial version
* working Absorber class
* support multiple pulse times
* much more testing
* better documentation
* add citation
* add github test action
* add github pypi action
* add github citation action
* add copyright stuff
* add ruff support
* use build.os for .readthedocs
* add more badges, tweak colors
