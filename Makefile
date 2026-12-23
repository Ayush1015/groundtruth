.PHONY: install index eval demo test api mcp clean

install:
	pip install -r requirements-dev.txt

index:
	python scripts/index_corpus.py --corpus corpus --artifacts artifacts

eval:
	PYTHONPATH=src python -m groundtruth.eval.harness --corpus corpus --artifacts artifacts --rebuild --json-out eval/report.json

eval-eager:
	PYTHONPATH=src python -m groundtruth.eval.harness --corpus corpus --artifacts artifacts --mode eager

demo:
	python scripts/demo.py --jd data/golden/jds.jsonl --jd-id jd01

test:
	pytest -q

api:
	uvicorn groundtruth.service.app:app --reload

mcp:
	python -m groundtruth.mcp_server.server

clean:
	rm -rf artifacts eval/report.json eval/report-eager.json .pytest_cache
