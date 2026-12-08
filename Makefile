.PHONY: install run test lint eval docker

install:
	pip install -e ".[dev]"

run:
	uvicorn app.api:app --reload --port 8000

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

eval:
	python scripts/evaluate.py --users 5

docker:
	docker build -t conversational-recommender . && docker run --rm -p 8000:8000 --env-file .env conversational-recommender
