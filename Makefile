.PHONY: up down verify test lint

up:
	docker compose up -d

down:
	docker compose down

verify:
	@uv run python -c "import mlx.core as mx; print('MLX device:', mx.default_device())"
	@curl -sf http://localhost:6333/readyz && echo " | Qdrant: READY"

test:
	uv run pytest -v

lint:
	uv run ruff check .
