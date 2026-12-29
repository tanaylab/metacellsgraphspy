NAME = metacellsgraphspy

MAX_LINE_LENGTH = 120

ALL_SOURCE_FILES = $(shell git ls-files)

PY_SOURCE_FILES = $(filter %.py, $(ALL_SOURCE_FILES))

RST_SOURCE_FILES = $(filter %.rst, $(ALL_SOURCE_FILES))

DOCS_SOURCE_FILES = $(filter-out docs/v0.1.0/%, $(filter docs/%, $(ALL_SOURCE_FILES)))

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys

for line in sys.stdin:
	match = re.match(r'^([a-zA-Z_-]+):.*?## (.*)$$', line)
	if match:
		target, help = match.groups()
		print("%-20s %s" % (target, help.replace('TODO-', 'TODO')))
endef
export PRINT_HELP_PYSCRIPT

help:
	@python3 -c "$$PRINT_HELP_PYSCRIPT" < $(MAKEFILE_LIST)

clean: clean-make clean-build clean-pyc clean-test clean-docs  ## remove all build, test, coverage and Python artifacts

clean-make:
	rm -fr .make.*

clean-build:
	rm -fr dist/
	rm -fr .eggs/
	find . -name '*.egg-info' -exec rm -fr {} +
	find . -name '*.egg' -exec rm -f {} +

clean-pyc:
	find . -name .mypy_cache -exec rm -fr {} +
	find . -name '*.pyc' -exec rm -f {} +
	find . -name '*.pyo' -exec rm -f {} +
	find . -name '*~' -exec rm -f {} +
	find . -name '__pycache__' -exec rm -fr {} +

clean-test:
	rm -f .coverage
	rm -fr htmlcov/
	rm -fr .pytest_cache

clean-docs:
	rm -fr docs/v0.1.0

TODO = todo$()x

pc: $(TODO) ci staged  ## check everything before commit

ci: precompile format vendored smells pytest docs dist  ## check everything in a CI server

# The Julia environment is compiled once, before the stages which load Julia, so that none of them compiles what
# another is compiling. It runs every time: a change in another package of the workspace makes the compiled files stale
# without changing any file of this one. It runs through juliacall, which compiles the glue package too. juliacall
# rejects the `@default` Julia and project of the Python environment, so they are resolved first.
.PHONY: precompile
precompile:  ## compile the Julia environment
	JX=$$(realpath $$(which julia)) \
	    && JP=$$($$JX -e 'print(dirname(Base.active_project()))') \
	    && PYTHON_JULIACALL_EXE=$$JX PYTHON_JULIACALL_PROJECT=$$JP \
	        python -c 'from juliacall import Main; Main.seval("using Pkg; Pkg.precompile()")'

.make.floss .make.pytest .make.docs: | precompile

# In a full build, the check that everything is staged runs after the docs, which write files into the repository.
# This lets the stages run in parallel (`make -j pc`). A stage run by itself is not affected.
ifneq ($(filter pc ci,$(MAKECMDGOALS)),)
staged: docs
endif

staged:  ## check everything is staged for git commit
	@if git status . | grep -q 'Changes not staged\|Untracked files'; \
	then \
	    git status; \
	    echo 'There are unstaged changes (run `git add .`).'; \
	    false; \
	else true; \
	fi

format: trailingspaces longlines linebreaks backticks fstrings isort black flake8 juliaformat ## check code format

trailingspaces: .make.trailingspaces  ## check for trailing spaces

REAL_SOURCE_FILES = \
    $(filter-out %.png, \
    $(filter-out %.svg, \
    $(filter-out docs/v0.1.0/%, \
    $(ALL_SOURCE_FILES))))

.make.trailingspaces: $(REAL_SOURCE_FILES)
	@echo "trailingspaces"
	@if grep -Hn '\s$$' $(REAL_SOURCE_FILES); \
	then \
	    echo 'Files contain trailing spaces (run `make reformat` or `make stripspaces`).'; \
	    false; \
	else true; \
	fi
	touch $@

longlines: .make.longlines  ## check for long lines in the files flake8 doesn't check

LONG_LINES_FILES = $(filter-out %.py, $(REAL_SOURCE_FILES))

.make.longlines: $(LONG_LINES_FILES)
	@echo "longlines"
	@if awk 'length > $(MAX_LINE_LENGTH) {print FILENAME ":" FNR ": " length " columns"; found = 1} END {exit !found}' \
	        $(LONG_LINES_FILES); \
	then \
	    echo 'Files contain lines longer than $(MAX_LINE_LENGTH) columns (fix manually).'; \
	    false; \
	else true; \
	fi
	touch $@

linebreaks: .make.linebreaks  ## check line breaks in Python code

.make.linebreaks: $(PY_SOURCE_FILES)
	@echo "linebreaks"
	@if grep -Hn "[^=*][^][/<>\"'a-zA-Z0-9_,:()#}{.?!\\=\`+-]$$" $(PY_SOURCE_FILES) | grep -v -- '--$$\|import \*$$'; \
	then \
	    echo 'Files wrap lines after instead of before an operator (fix manually).'; \
	    false; \
	fi
	touch $@

backticks: .make.backticks  ## check usage of backticks in documentation

.make.backticks: $(PY_SOURCE_FILES) $(RST_SOURCE_FILES)
	@echo "backticks"
	@OK=true; \
	for FILE in $(PY_SOURCE_FILES) $(RST_SOURCE_FILES); \
	do \
	    if ( sed 's/`genindex`/genindex/;s/``\([^`]*\)``/\1/g;s/:[^ :]*:`[^`]*`/_/g;s/`\([^`]*\)`_/\1_/g' "$$FILE" \
               | grep --label "$$FILE" -n -H '`' \
               | grep -v 'NOT BACKTICKS' \
               ) \
	    then OK=false; \
	    fi; \
	done; \
	if $$OK; \
	then true; \
	else \
	    echo 'Documentation contains invalid ` markers (fix manually).'; \
	    false; \
	fi
	touch $@

fstrings: .make.fstrings  ## check f-strings in Python code

.make.fstrings: $(PY_SOURCE_FILES)
	@echo "fstrings"
	@if grep -Hn '^[^"]*\("\([^"]\|\\"\)*"[^"]*\)*[^f]"\([^"]\|\\"\)*{' $(PY_SOURCE_FILES) | grep -v 'NOT F-STRING'; \
	then \
	    echo 'Strings appear to be f-strings, but are not (fix manually).'; \
	    false; \
	fi
	touch $@

isort: .make.isort  ## check imports with isort

.make.isort: $(PY_SOURCE_FILES)
	isort --line-length $(MAX_LINE_LENGTH) --force-single-line-imports --check $(NAME) tests
	touch $@

$(TODO): .make.$(TODO)  ## check there are no leftover TODO-X

.make.$(TODO): $(REAL_SOURCE_FILES)
	@echo 'grep -n -i $(TODO) $$(REAL_SOURCE_FILES)'
	@if grep -n -i $(TODO) $(REAL_SOURCE_FILES); \
	then \
	    echo "Files contain $(TODO) markers (fix manually)."; \
	    false; \
	else true; \
	fi
	touch $@

black: .make.black  ## check format with black

.make.black: $(PY_SOURCE_FILES)
	black --line-length $(MAX_LINE_LENGTH) --target-version py311 --check $(NAME) tests
	touch $@

flake8: .make.flake8  ## check format with flake8

.make.flake8: $(PY_SOURCE_FILES)
	flake8 --max-line-length $(MAX_LINE_LENGTH) --ignore F401,E402,F403,W503,E704,E722 $(NAME) tests
	touch $@

JL_SOURCE_FILES = $(filter %.jl, $(ALL_SOURCE_FILES))

JULIA_FORMAT = julia --project=$(NAME)/julia/format_env -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()' \
    && julia --project=$(NAME)/julia/format_env -e

juliaformat: .make.juliaformat  ## check format of Julia code with JuliaFormatter

.make.juliaformat: $(JL_SOURCE_FILES) $(NAME)/julia/.JuliaFormatter.toml
	@echo "juliaformat"
	@if ! $(JULIA_FORMAT) 'using JuliaFormatter; exit(format("$(NAME)/julia"; overwrite = false) ? 0 : 1)'; \
	then \
	    echo 'Julia files are not formatted (run `make reformat` or `make juliaformatify`).'; \
	    false; \
	fi
	touch $@

# The module which metacellsgraphsts' generator writes from its functions and constants files. It comes from one
# metacellsgraphsts commit, by default the `main` of the clone. Use `make fetch_vendored COMMIT=<commit>` to fetch from
# another commit, and `METACELLS_GRAPHS_TS=<clone>` to fetch from another clone. The first line of `vendored/SOURCE`
# names the metacellsgraphsts commit. Its second line is the first line of metacellsgraphsts' own `vendored/SOURCE`,
# which names the somegraphsts commit it vendors. The module imports somegraphspy's names, so a test checks this is
# the somegraphsts commit which somegraphspy vendors.
METACELLS_GRAPHS_TS ?= ../metacellsgraphsts
COMMIT ?= main
SCHEMA_FILE = metacellsgraphs_schema.py

fetch_vendored:  ## fetch the module vendored from metacellsgraphsts, and record it in $(NAME)/vendored/SOURCE
	@set -e -o pipefail; \
	COMMIT=$$(git -C $(METACELLS_GRAPHS_TS) rev-parse --short=8 "$(COMMIT)^{commit}"); \
	git -C $(METACELLS_GRAPHS_TS) show "$$COMMIT:dist/python/$(SCHEMA_FILE)" > $(NAME)/$(SCHEMA_FILE); \
	mkdir -p $(NAME)/vendored; \
	(echo "metacellsgraphsts $$COMMIT"; git -C $(METACELLS_GRAPHS_TS) show "$$COMMIT:vendored/SOURCE" | sed -n 1p; \
	    sha256sum $(NAME)/$(SCHEMA_FILE)) > $(NAME)/vendored/SOURCE

vendored: .make.vendored  ## check the vendored module is the one recorded in $(NAME)/vendored/SOURCE

.make.vendored: $(NAME)/vendored/SOURCE $(NAME)/$(SCHEMA_FILE)
	@echo "vendored"
	@if ! tail -n +3 $(NAME)/vendored/SOURCE | sha256sum --check --quiet; \
	then \
	    echo 'The vendored module differs from $(NAME)/vendored/SOURCE (run `make fetch_vendored`).'; \
	    false; \
	fi
	touch $@

reformat: stripspaces isortify blackify juliaformatify  ## reformat code

stripspaces:  # strip trailing spaces
	@echo stripspaces
	@for FILE in $$(grep -l '\s$$' $$(git ls-files | grep -v docs/v)); \
	do sed -i -s 's/\s\s*$$//' $$FILE; \
	done

isortify:  ## sort imports with isort
	isort --line-length $(MAX_LINE_LENGTH) --force-single-line-imports $(NAME) tests

blackify:  ## reformat with black
	black --line-length $(MAX_LINE_LENGTH) --target-version py311 $(NAME) tests

juliaformatify:  ## reformat Julia code with JuliaFormatter
	$(JULIA_FORMAT) 'using JuliaFormatter; format("$(NAME)/julia")'

smells: mypy pylint floss  ## check for code smells

pylint: .make.pylint  ## check code with pylint

.make.pylint: $(PY_SOURCE_FILES)
	pylint --good-names=X \
	    --disable=fixme,protected-access,wrong-import-position,no-name-in-module,too-many-arguments,too-many-locals \
	    --disable=too-many-public-methods,too-few-public-methods,bare-except,line-too-long \
	    $(NAME) tests
	touch $@

mypy: .make.mypy  ## check code with mypy

.make.mypy: $(PY_SOURCE_FILES)
	mypy $(NAME) tests
	touch $@

# Floss checks the Julia rules (from JuliaPackageTools) on the Julia package, loaded as Python loads it.
JULIA_PACKAGE_TOOLS ?= ../JuliaPackageTools

floss: .make.floss  ## check the Julia package with floss

.make.floss: $(JL_SOURCE_FILES) $(JULIA_PACKAGE_TOOLS)/floss.jl $(JULIA_PACKAGE_TOOLS)/package_methods.jl
	python -c 'import $(NAME); from juliacall import Main; Main.cd("$(NAME)/julia/MetacellsGraphsPy"); \
	    Main.include("$(abspath $(JULIA_PACKAGE_TOOLS))/floss.jl")'
	touch $@

pytest: .make.pytest  ## run tests on the active Python with pytest

# Julia runs a single thread here because juliacall segfaults at interpreter exit under pytest when Julia has several
# threads. This is unrelated to the tests themselves, which all pass before the crash; see SG_PLAN.md for the analysis.
.make.pytest: $(PY_SOURCE_FILES)
	PYTHON_JULIACALL_THREADS=1 `which pytest` -vv -s --cov=$(NAME) --cov-report=html --cov-report=term \
	    --no-cov-on-fail --maxfail=1 tests
	touch $@

.PHONY: docs
docs: .make.docs  ## generate HTML documentation

.make.docs: $(DOCS_SOURCE_FILES) $(PY_SOURCE_FILES) $(RST_SOURCE_FILES)
	$(MAKE) -C docs clean
	$(MAKE) -C docs html
	sed -i 's/</\n</g' docs/v0.1.0/html/*.html
	@echo "Results in docs/v0.1.0/html/index.html"
	touch $@

.PHONY: publish_docs
publish_docs:  ## publish the manual which the gate built to the GitHub pages (after pushing its commit)
	./publish_docs.sh

dist: .make.dist  ## builds the release distribution package

.make.dist: staged $(ALL_SOURCE_FILES)
	rm -rf dist/
	python3 setup.py sdist
	twine check dist/*
	touch $@

tags: $(PY_SOURCE_FILES)  ## generate a tags file for vi
	ctags $(PY_SOURCE_FILES)
