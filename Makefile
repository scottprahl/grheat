PACKAGE         := grheat

# the physverify tests are run locally by physverify-test, not in CI
TEST_ARGS       := tests --ignore=tests/test_all_notebooks.py --ignore=tests/test_physverify.py
PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py .github/scripts/update_citation.py docs/conf.py docs/images/make_readme_images.py
RST_API_TARGETS := docs/exponential_column_source.rst docs/exponential_volume_source.rst docs/line.rst docs/plane.rst docs/point.rst
EXTRA_RCHECKS   := physverify-test
REALCLEAN_PATHS := build

include common.mk

## physverify-test - Compare results with independent physics (local only)
.PHONY: physverify-test
physverify-test:
	$(RUN) pytest $(PYTEST_OPTS) --verbose tests/test_physverify.py

## readme          - Remake images in readme
.PHONY: readme
readme:
	$(RUN) python docs/images/make_readme_images.py
