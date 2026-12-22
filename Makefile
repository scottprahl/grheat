PACKAGE         := grheat

PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py .github/scripts/update_citation.py docs/conf.py docs/images/make_readme_images.py
RST_API_TARGETS := docs/exponential_column_source.rst docs/exponential_volume_source.rst docs/line.rst docs/plane.rst docs/point.rst
REALCLEAN_PATHS := build

include common.mk

## readme         - Remake images in readme
.PHONY: readme
readme:
	$(RUN) python docs/images/make_readme_images.py
