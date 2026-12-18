# Developer shortcuts.  `make test` = clean install of the pinned dependencies + the whole test suite.
PY ?= python
VENV ?= .venv

.PHONY: install test test-fast lint docker

install:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -r requirements.lock
	$(VENV)/bin/pip install -e ".[dev,ml,mne]"

test: install
	$(VENV)/bin/python -m pytest

test-fast:
	$(PY) -m pytest -x -q

lint:
	$(PY) -m ruff check src tests scripts

docker:
	docker build -t neurolens .
