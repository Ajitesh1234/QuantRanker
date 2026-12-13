.PHONY: install test lint demo validate run signals app all

install:
	pip install -e ".[dev]"

test:
	python -m pytest

lint:
	ruff check .

demo:            ## offline, synthetic data, ~15 s
	python -m quantranker demo

validate:        ## known-answer synthetic worlds (no signal / planted signal / placebo)
	python -m quantranker validate

run:             ## real data: download, walk-forward, results/ + README table
	python -m quantranker run --update-readme

signals:         ## score the latest trading day
	python -m quantranker signals

app:
	streamlit run app.py

all: install test run signals
