PACKAGE         := grheat
GITHUB_USER     := scottprahl

PY_VERSION      ?= 3.15
VENV            ?= .venv
UV              ?= uv
RUN             := $(UV) run --extra dev
RUN_DOCS        := $(UV) run --extra docs
RUN_LITE        := $(UV) run --extra lite
RM              ?= rm -f
RMR             ?= rm -rf

DOCS_DIR        := docs
HTML_DIR        := $(DOCS_DIR)/_build/html
OUT_ROOT        := _site
OUT_DIR         := $(OUT_ROOT)/$(PACKAGE)
STAGE_DIR       := .lite_src
DOIT_DB         := .jupyterlite.doit.db
LITE_CONFIG     := $(PACKAGE)/jupyter_lite_config.json

PAGES_BRANCH    := gh-pages
WORKTREE        := .gh-pages
REMOTE          := origin

HOST            := 127.0.0.1
PORT            := 8000

PYTEST_OPTS     :=
SPHINX_OPTS     := -T -E -b html -d $(DOCS_DIR)/_build/doctrees -D language=en
LINT_TARGETS    := grheat tests .github docs/conf.py docs/images/make_readme_images.py $(DOCS_DIR)/*.ipynb
PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py .github/scripts/update_citation.py docs/conf.py docs/images/make_readme_images.py
YAML_TARGETS    := .github/workflows/citation.yaml .github/workflows/pypi.yaml .github/workflows/test.yaml .readthedocs.yaml
RST_API_TARGETS := $(DOCS_DIR)/exponential_column_source.rst $(DOCS_DIR)/exponential_volume_source.rst $(DOCS_DIR)/line.rst $(DOCS_DIR)/plane.rst $(DOCS_DIR)/point.rst
RST_TARGETS     := README.rst CHANGELOG.rst

.PHONY: help
help:
	@echo "Setup Targets:"
	@echo "  venv            - Create/sync $(VENV) (python $(PY_VERSION), all extras)"
	@echo ""
	@echo "Build Targets:"
	@echo "  dist            - Build sdist+wheel locally"
	@echo "  html            - Build Sphinx HTML documentation"
	@echo "  lab             - Start jupyterlab"
	@echo "  readme          - README image generation"
	@echo "  citation        - Set CITATION.cff/README citation to __version__ and today"
	@echo ""
	@echo "Test Targets:"
	@echo "  test            - Run pytest on python files"
	@echo "  physverify-test - Physics verification checks (local only, not run in CI)"
	@echo "  note-test       - Test all notebooks for errors"
	@echo "  coverage        - Coverage report (terminal + htmlcov/)"
	@echo ""
	@echo "Check Targets:"
	@echo "  rcheck          - All release checks (realclean, static checks, tests, builds)"
	@echo "  black-check     - Check .py and .ipynb formatting with black"
	@echo "  manifest-check  - Validate MANIFEST"
	@echo "  pylint-check    - Lint with pylint (alias: lint)"
	@echo "  pyroma-check    - Validate overall packaging"
	@echo "  rst-check       - Validate all RST files"
	@echo "  ruff-check      - Lint .py and .ipynb files with ruff"
	@echo "  twine-check     - Validate dist/* metadata for PyPI"
	@echo "  yaml-check      - Validate YAML files"
	@echo ""
	@echo "JupyterLite Targets:"
	@echo "  lite            - Build JupyterLite site into $(OUT_DIR)"
	@echo "  lite-serve      - Serve $(OUT_DIR) at http://$(HOST):$(PORT)"
	@echo "  lite-deploy     - Upload to github"
	@echo ""
	@echo "Clean Targets:"
	@echo "  clean           - Remove build caches and docs output"
	@echo "  lite-clean      - Remove JupyterLite outputs"
	@echo "  realclean       - clean + remove $(VENV) and uv.lock"

.PHONY: venv sync
venv sync:
	@$(UV) sync --python $(PY_VERSION) --extra dev --extra docs --extra lite

.PHONY: dist
dist:
	@$(RUN) python -m build

.PHONY: citation
citation:
	@$(RUN) python .github/scripts/update_citation.py --local

.PHONY: readme
readme:
	$(RUN) python docs/images/make_readme_images.py

.PHONY: test
test:
	@$(RUN) pytest $(PYTEST_OPTS) tests --ignore=tests/test_all_notebooks.py --ignore=tests/test_physverify.py

.PHONY: physverify-test
physverify-test:
	@$(RUN) pytest $(PYTEST_OPTS) --verbose tests/test_physverify.py

.PHONY: coverage
coverage:
	@$(RM) .coverage
	@$(RUN) pytest $(PYTEST_OPTS) tests --ignore=tests/test_all_notebooks.py --ignore=tests/test_physverify.py \
	    --cov --cov-report= --cov-fail-under=0
	@$(RUN) coverage report
	@$(RUN) coverage html
	@echo "HTML report in htmlcov/index.html"

.PHONY: note-test
note-test:
	@$(RUN) pytest $(PYTEST_OPTS) --verbose tests/test_all_notebooks.py

.PHONY: html
html:
	@mkdir -p "$(HTML_DIR)"
	$(RUN_DOCS) sphinx-build $(SPHINX_OPTS) "$(DOCS_DIR)" "$(HTML_DIR)"
	@command -v open >/dev/null 2>&1 && open "$(HTML_DIR)/index.html" || true

.PHONY: pylint-check lint
pylint-check lint:
	@$(RUN) pylint $(PYLINT_TARGETS)

.PHONY: yaml-check
yaml-check:
	@$(RUN) yamllint $(YAML_TARGETS)

.PHONY: rst-check
rst-check:
	@$(RUN) rstcheck $(RST_TARGETS)
	@$(RUN) rstcheck --ignore-directives automodapi $(RST_API_TARGETS)

.PHONY: ruff-check
ruff-check:
	@$(RUN) ruff check $(LINT_TARGETS)

.PHONY: black-check
black-check:
	@$(RUN) black --check $(LINT_TARGETS)

.PHONY: manifest-check
manifest-check:
	@$(RUN) check-manifest

.PHONY: pyroma-check
pyroma-check:
	@$(RUN) pyroma -d .

.PHONY: twine-check
twine-check:
	@test -d dist || { echo "run 'make dist' first"; exit 1; }
	@$(RUN) twine check --strict dist/*

.PHONY: rcheck
rcheck:
	@echo "==> Running all release checks"
	@echo "==> Fresh environment"
	@$(MAKE) realclean
	@$(MAKE) venv
	@echo "==> Static checks"
	@$(MAKE) yaml-check
	@$(MAKE) rst-check
	@$(MAKE) ruff-check
	@$(MAKE) black-check
	@$(MAKE) pylint-check
	@$(MAKE) manifest-check
	@$(MAKE) pyroma-check
	@echo "==> Tests"
	@$(MAKE) test
	@$(MAKE) physverify-test
	@$(MAKE) note-test
	@$(MAKE) coverage
	@echo "==> Builds (lite also builds dist)"
	@$(MAKE) html
	@$(MAKE) lite
	@$(MAKE) twine-check
	@echo "==> Release checks complete"

.PHONY: lite
lite: lite-clean dist $(LITE_CONFIG)
	@echo "==> Staging notebooks from $(DOCS_DIR) -> $(STAGE_DIR)"
	@mkdir -p "$(STAGE_DIR)"
	cp $(DOCS_DIR)/*.ipynb "$(STAGE_DIR)"
	$(RUN) python -m jupyter nbconvert --clear-output --inplace "$(STAGE_DIR)"/*.ipynb

	@echo "==> Building JupyterLite"
	@$(RUN_LITE) jupyter lite build \
		--config="$(LITE_CONFIG)" \
		--contents="$(STAGE_DIR)" \
		--output-dir="$(OUT_DIR)"
	@touch "$(OUT_DIR)/.nojekyll"

.PHONY: lite-serve
lite-serve:
	@test -d "$(OUT_DIR)" || { echo "run 'make lite' first"; exit 1; }
	@echo "Serving at"
	@echo "   http://$(HOST):$(PORT)/$(PACKAGE)/?disableCache=1"
	@echo ""
	$(RUN) python -m http.server -d "$(OUT_ROOT)" --bind $(HOST) $(PORT)

.PHONY: lite-deploy
lite-deploy:
	@echo "==> Sanity check"
	@test -d "$(OUT_DIR)" || { echo "Run 'make lite' first"; exit 1; }

	@echo "==> Ensure $(PAGES_BRANCH) branch exists"
	@if ! git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	  CURRENT=$$(git branch --show-current); \
	  git switch --orphan $(PAGES_BRANCH); \
	  git commit --allow-empty -m "Initialize $(PAGES_BRANCH)"; \
	  git switch $$CURRENT; \
	fi

	@echo "==> Setup deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	@$(RMR) "$(WORKTREE)"
	@git worktree add "$(WORKTREE)" "$(PAGES_BRANCH)"
	@git -C "$(WORKTREE)" pull "$(REMOTE)" "$(PAGES_BRANCH)" 2>/dev/null || true

	@echo "==> Deploy $(OUT_DIR) -> $(WORKTREE)"
	@rsync -a --delete --exclude ".git*" "$(OUT_DIR)/" "$(WORKTREE)/"
	@touch "$(WORKTREE)/.nojekyll"
	@date -u +"%Y-%m-%d %H:%M:%S UTC" > "$(WORKTREE)/.pages-ping"

	@echo "==> Commit & push"
	@cd "$(WORKTREE)" && \
	  git add -A && \
	  if git diff --quiet --cached; then \
	    echo "No changes to deploy"; \
	  else \
	    git commit -m "Deploy $$(date -u +'%Y-%m-%d %H:%M:%S UTC')" && \
	    git push "$(REMOTE)" "$(PAGES_BRANCH)" && \
	    echo "Deployed to https://$(GITHUB_USER).github.io/$(PACKAGE)/"; \
	  fi

.PHONY: lab
lab:
	@echo "==> Launching JupyterLab with uv-managed environment"
	$(RUN) python -m jupyter lab --ServerApp.root_dir="$(CURDIR)"

.PHONY: lite-clean
lite-clean:
	@echo "==> Cleaning JupyterLite build artifacts"
	@$(RMR) "$(STAGE_DIR)"
	@$(RMR) "$(OUT_ROOT)"
	@$(RMR) "$(DOIT_DB)"
	@$(RMR) .cache dist $(PACKAGE).egg-info build

.PHONY: clean
clean: lite-clean
	@echo "==> Cleaning build artifacts"
	@find . -name '__pycache__' -type d -exec $(RMR) {} +
	@find . -name '.DS_Store' -type f -delete
	@find . -name '.ipynb_checkpoints' -type d -prune -exec $(RMR) {} +
	@find . -name '.pytest_cache' -type d -prune -exec $(RMR) {} +
	@$(RMR) .ruff_cache htmlcov
	@$(RM) .coverage
	@$(RMR) docs/api docs/_build docs/.jupyter

.PHONY: realclean
realclean: clean
	@echo "==> Deep cleaning: removing venv and deployment worktree"
	@git worktree remove "$(WORKTREE)" --force 2>/dev/null || true
	@git worktree prune || true
	$(RMR) "$(WORKTREE)"
	$(RMR) "$(VENV)"
	@$(RM) uv.lock
