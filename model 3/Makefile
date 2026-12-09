.PHONY: setup test lint format build-index build-graph run-cli run-api

setup:
	pip install -e .[dev]

test:
	pytest

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

build-index:
	python -m bdlegal.data.load
	python -m bdlegal.data.chunk
	python -m bdlegal.retrieval.bm25 --build
	python -m bdlegal.retrieval.dense --build

build-graph:
	python -m bdlegal.graph.build

run-cli:
	python -m bdlegal.app.cli

run-api:
	uvicorn bdlegal.app.api:app --reload
