.PHONY: clean clean-pyc clean-build help

help: ## Show this help message
	@echo "Available targets:"
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

clean: clean-pyc clean-build ## Remove all cache files and build artifacts

clean-pyc: ## Remove Python file artifacts
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*~" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +

clean-build: ## Remove build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf .eggs/
	rm -rf *.egg-info/

run-local: ## Run pipeline in local mode
	uv run python run_pipeline.py --config src/config/local.yaml

run-aws: ## Run pipeline in AWS mode
	uv run python run_pipeline.py --config src/config/sample.yaml

mlflow-up: ## Start MLflow tracking server
	docker compose up -d mlflow

mlflow-down: ## Stop MLflow tracking server
	docker compose down

install: ## Install dependencies using uv
	uv sync

test: ## Run tests
	uv run pytest tests/

lint: ## Run linting
	uv run ruff check .
	uv run ruff format --check .

format: ## Format code
	uv run ruff format .