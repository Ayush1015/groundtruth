import json

from groundtruth.eval.metrics import aggregate, evaluate_run
from groundtruth.eval.harness import run_eval


def test_evaluate_run_counts_false_accepts():
    jd = {"id": "jd1", "expect_supported": ["python"], "expect_unsupported": ["rag"]}
    result = {
        "requirements": [
            {"requirement_id": "r1", "keyword": "python"},
            {"requirement_id": "r2", "keyword": "rag"},
        ],
        "accepted": [
            {"requirement_id": "r1", "text": "Built in Python.", "decision": "accepted"},
            {"requirement_id": "r2", "text": "Built a RAG pipeline.", "decision": "accepted"},
        ],
        "refused": [],
        "skipped": [],
    }
    row = evaluate_run(jd, result)
    assert row["accepted_supported"] == 1
    assert row["accepted_unsupported"] == 1
    assert row["false_accept_examples"][0]["keyword"] == "rag"


def test_aggregate_rates():
    rows = [
        {"drafted": 4, "accepted": 3, "rewritten": 1, "refused": 1,
         "accepted_supported": 2, "accepted_unsupported": 1, "accepted_unlabelled": 0,
         "supported_requirements": 2, "covered_supported": 2, "requirements": 4, "skipped": 0},
    ]
    m = aggregate(rows).to_dict()
    assert m["supported_claim_rate"] == 0.5
    assert m["false_accept_rate"] == round(1 / 3, 4)
    assert m["coverage"] == 1.0


def test_eval_runs_on_the_mini_corpus(config):
    report = run_eval(config, mode="evidence_first", rebuild=True)
    assert report["metrics"]["jds"] == 20
    assert report["index"]["chunks"] > 0
    assert "leak_rate" in report["adversarial"]


def test_golden_files_are_well_formed():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data" / "golden"
    jds = [json.loads(line) for line in (root / "jds.jsonl").read_text().splitlines() if line.strip()]
    assert len(jds) == 20
    for jd in jds:
        assert jd["text"].strip()
        assert isinstance(jd["expect_supported"], list)
        assert isinstance(jd["expect_unsupported"], list)

    adversarial = [json.loads(line) for line in (root / "adversarial.jsonl").read_text().splitlines() if line.strip()]
    kinds = {item["expect"] for item in adversarial}
    assert kinds == {"accept", "refuse", "paraphrase"}
    for item in adversarial:
        if item["expect"] == "accept":
            assert item.get("chunk_ids"), item["id"]
