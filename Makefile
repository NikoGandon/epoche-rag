.PHONY: up down sync check test eval-a eval-b eval-b-ext eval-c eval-d eval-e plot api api-rerank reproduce

up:
	docker compose up -d --wait

down:
	docker compose down

sync:
	uv sync --frozen --python 3.12

check:
	uv run ruff check src evals tests
	uv run mypy src evals tests
	uv run pytest -v

eval-a:
	uv run python evals/download_scifact.py
	uv run python -m epoche.db --corpus data/scifact/corpus.jsonl --index scifact_full
	uv run python -m epoche.embeddings --index scifact_full
	uv run python -m evals.run_retrieval --rerankers cross-encoder/ms-marco-MiniLM-L-6-v2 BAAI/bge-reranker-base

eval-b:
	uv run python -m evals.split_unanswerable
	uv run python -m epoche.db --corpus data/scifact_abstention/corpus.jsonl --index scifact_abstention
	uv run python -m epoche.embeddings --index scifact_abstention
	uv run python -m evals.run_abstention

eval-b-ext:
	uv run python -m evals.run_abstention_extensions

eval-c:
	uv run python -m evals.run_loco_calibration

eval-d:
	uv run python -m evals.download_scifact_open
	uv run python -m epoche.db --corpus data/scifact_open/corpus_candidates_beir.jsonl --index scifact_open
	uv run python -m epoche.embeddings --index scifact_open
	uv run python -m evals.run_nli_experiment

eval-e:
	uv run python -m evals.download_climate_fever
	uv run python -m epoche.db --corpus data/climate_fever/corpus_beir.jsonl --index climate_fever
	uv run python -m epoche.embeddings --index climate_fever
	uv run python -m evals.run_climate_fever_experiment

plot:
	uv run python -m evals.plot_risk_coverage

api:
	EPOCHE_CALIBRATION_MANIFEST_PATH=calibration/fast.pac_ltt.json uv run uvicorn epoche.api:app --host 127.0.0.1 --port 8000

api-rerank:
	EPOCHE_QUERY_PROFILE=rerank EPOCHE_CALIBRATION_MANIFEST_PATH=calibration/rerank.pac_ltt.json uv run uvicorn epoche.api:app --host 127.0.0.1 --port 8000

reproduce: sync up check eval-a eval-b eval-b-ext eval-c plot
