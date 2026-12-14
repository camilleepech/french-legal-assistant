.PHONY: check-dataset help env up down logs ps models load-hf ingest-sample bootstrap update ask eval test lint n8n-import export-kb

API = docker compose exec lexfr-api
SPLIT ?= test
MODELS ?=
Q ?= Quelle est la durée maximale de la période d'essai d'un cadre en CDI ?

help:            ## show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

env:             ## create .env from the template
	@test -f .env || cp .env.example .env && echo ".env ready — edit secrets!"

up: env          ## build and start the whole stack
	docker compose up -d --build

down:            ## stop the stack (data volumes are kept)
	docker compose down

logs:            ## follow logs
	docker compose logs -f --tail=100

ps:              ## service status
	docker compose ps

models:          ## (re)pull Ollama models
	docker compose run --rm ollama-pull

load-hf:         ## FAST: load pre-embedded codes (LEXFR_CODES) from AgentPublic/legi
	$(API) lexfr load-hf

ingest-sample:   ## index the test fixtures (smoke test, a few seconds)
	docker compose cp tests/fixtures lexfr-api:/tmp/fixtures
	$(API) lexfr ingest /tmp/fixtures/legi

bootstrap:       ## SLOW: download the full DILA dump and embed LEXFR_CODES on CPU
	$(API) lexfr bootstrap

update:          ## apply new daily DILA archives
	$(API) lexfr update

ask:             ## make ask Q="votre question"
	$(API) lexfr ask "$(Q)"

eval:            ## run the evaluation (all strategies, test split; e.g. make eval SPLIT=dev MODELS="lexfr lexfr-baseline")
	$(API) python eval/run_eval.py --api http://localhost:8000 --out eval/results --split $(SPLIT) $(if $(MODELS),--models $(MODELS))

check-dataset:   ## check that every gold article of the question set exists in the index
	$(API) python eval/check_dataset.py --api http://localhost:8000

export-kb:       ## export the index as Markdown for an Open WebUI Knowledge collection
	$(API) lexfr export-markdown /data/processed/markdown

n8n-import:      ## import the n8n workflows
	docker compose exec n8n n8n import:workflow --separate --input=/workflows

test:            ## unit tests (local venv)
	pytest -q

lint:
	ruff check src tests eval finetune openwebui
