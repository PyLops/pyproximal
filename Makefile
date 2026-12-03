PIP := $(shell command -v pip3 2> /dev/null || command which pip 2> /dev/null)
PYTHON := $(shell command -v python3 2> /dev/null || command which python 2> /dev/null)
UV := $(shell command -v uv 2> /dev/null || command which uv 2> /dev/null)
NOX := $(shell command -v nox 2> /dev/null || command which nox 2> /dev/null)

.PHONY: install_conda dev-install_conda dev-install_conda_arm
.PHONY: dev-install_uv dev-install_uvcu12 dev-install_uvcu13
.PHONY: tests tests_uv tests_nox doc doc_uv docupdate docupdate_uv servedoc servedoc_uv
.PHONY: lint lint_uv typeannot typeannot_uv coverage coverage_uv
.PHONY: spellcheck spellcheck_uv

pipcheck:
ifndef PIP
	$(error "Ensure pip or pip3 are in your PATH")
endif
	@echo Using pip: $(PIP)

pythoncheck:
ifndef PYTHON
	$(error "Ensure python or python3 are in your PATH")
endif
	@echo Using python: $(PYTHON)

uvcheck:
ifndef UV
	$(error "Ensure uv is in your PATH")
endif
	@echo Using uv: $(UV)

noxcheck:
ifndef NOX
	$(error "Ensure nox is in your PATH")
endif
	@echo Using nox: $(NOX)

install_conda:
	conda env create -f environment.yml && source ${CONDA_PREFIX}/etc/profile.d/conda.sh && conda activate pyproximal && pip install .

dev-install_conda:
	conda env create -f environment-dev.yml && source ${CONDA_PREFIX}/etc/profile.d/conda.sh && conda activate pyproximal && pip install -e .

dev-install_conda_arm:
	conda env create -f environment-dev-arm.yml && source ${CONDA_PREFIX}/etc/profile.d/conda.sh && conda activate pyproximal && pip install -e .

dev-install_uv:
	# Create virtual environment and install pyproximal in it (editable mode) using uv
	make uvcheck
	$(UV) sync --locked --extra advanced --all-groups

dev-install_uvcu12:
	# Create virtual environment and install pyproximal in it (editable mode) using uv with CUDA 12
	make uvcheck
	$(UV) sync --locked --extra advanced --extra gpu-cu12 --all-groups

dev-install_uvcu13:
	# Create virtual environment and install pyproximal in it (editable mode) using uv with CUDA 13
	make uvcheck
	$(UV) sync --locked --extra advanced --extra gpu-cu13 --all-groups

tests:
	make pythoncheck
	pytest

tests_uv:
	make uvcheck
	$(UV) run pytest

tests_nox:
	make noxcheck
	$(NOX) -s tests

doc:
	cd docs && rm -rf source/api/generated && rm -rf source/gallery &&\
	rm -rf source/tutorials && rm -rf source/examples &&\
	rm -rf build && make html && cd ..

doc_uv:
	make uvcheck
	cd docs  && rm -rf source/api/generated && rm -rf source/gallery &&\
	rm -rf source/tutorials && rm -rf source/examples &&\
	rm -rf build && $(UV) run make html && cd ..

docupdate:
	make pythoncheck
	cd docs && make html && cd ..

docupdate_uv:
	make uvcheck
	cd docs && $(UV) run make html && cd ..

servedoc:
	make pythoncheck
	$(PYTHON) -m http.server --directory docs/build/html/

servedoc_uv:
	make uvcheck
	$(UV) run python -m http.server --directory docs/build/html/

lint:
	ruff check docs/source examples/ pyproximal/ pytests/ tutorials/

lint_uv:
	make uvcheck
	$(UV) run ruff check docs/source examples/ pyproximal/ pytests/ tutorials/

spellcheck:
	# Run cspell spell checker on all tracked files (via pre-commit)
	make pythoncheck
	pre-commit run cspell --all-files

spellcheck_uv:
	# Run cspell spell checker on all tracked files (via pre-commit) using uv
	make uvcheck
	$(UV) run pre-commit run cspell --all-files

typeannot:
	mypy pyproximal/

typeannot_uv:
	make uvcheck
	$(UV) run mypy pyproximal/

coverage:
	coverage run --source=pyproximal -m pytest && \
	coverage xml && coverage html && $(PYTHON) -m http.server --directory htmlcov/

coverage_uv:
	make uvcheck
	$(UV) run coverage run --source=pyproximal -m pytest  &&\
	$(UV) run coverage xml &&\
	$(UV) run coverage html  &&\
	$(UV) run python -m http.server --directory htmlcov/
