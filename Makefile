COMPOSE := docker compose
IMAGE   := rag-backend:latest

.DEFAULT_GOAL := help

.PHONY: help build up down reload-env restart logs ps health clean-data \
        venv install run test

## ---- Docker (Compose) -----------------------------------------------------

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## Build (or rebuild) the API image
	$(COMPOSE) build

up: ## Build and start the stack in the background
	$(COMPOSE) up --build -d

down: ## Stop and remove the stack
	$(COMPOSE) down

reload-env: ## Recreate the API container to pick up .env changes (e.g. provider swap) — NOT `restart`: Docker only re-injects env vars on container creation
	$(COMPOSE) up -d

restart: ## Restart the API container process (does NOT reload .env — use reload-env for that)
	$(COMPOSE) restart api

logs: ## Tail the API container logs
	$(COMPOSE) logs -f api

ps: ## Show stack container status
	$(COMPOSE) ps

health: ## Curl the running API's /health endpoint
	curl -s http://127.0.0.1:8000/health | python3 -m json.tool

clean-data: ## Stop the stack and wipe the persisted vector store + uploads
	$(COMPOSE) down
	rm -rf data/chroma/* data/uploads/*
	@echo "Knowledge base and uploads cleared (Chroma + uploads dirs reset)."

## ---- Local development (venv) ---------------------------------------------

venv: ## Create a virtualenv at .venv
	python3 -m venv .venv

install: ## Install dependencies into .venv
	.venv/bin/pip install -r requirements.txt

run: ## Run the API locally with auto-reload (uses .venv)
	.venv/bin/uvicorn app.main:app --reload

test: ## Run the test suite (uses .venv)
	.venv/bin/pytest
