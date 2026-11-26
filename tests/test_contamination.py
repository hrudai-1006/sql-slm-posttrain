import json

from src.data.contamination import audit


def test_audit_pass(tmp_path):
    train = str(tmp_path / "train.jsonl")
    test = str(tmp_path / "test.jsonl")
    with open(train, "w") as f:
        f.write(json.dumps({"db_id": "db1", "question": "q1", "sql": "SELECT 1"}) + "\n")
    with open(test, "w") as f:
        f.write(json.dumps({"db_id": "db2", "question": "q2", "sql": "SELECT 2"}) + "\n")
    out = str(tmp_path / "audit.json")
    rep = audit([train], test, out)
    assert rep["pass"] is True


def test_audit_fail_db(tmp_path):
    train = str(tmp_path / "train.jsonl")
    test = str(tmp_path / "test.jsonl")
    with open(train, "w") as f:
        f.write(json.dumps({"db_id": "db1", "question": "q1", "sql": "SELECT 1"}) + "\n")
    with open(test, "w") as f:
        f.write(json.dumps({"db_id": "db1", "question": "q2", "sql": "SELECT 2"}) + "\n")
    out = str(tmp_path / "audit.json")
    rep = audit([train], test, out)
    assert rep["pass"] is False
