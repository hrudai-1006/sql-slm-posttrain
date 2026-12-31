from fastapi.testclient import TestClient

from src.serving.server import app

client = TestClient(app)


def test_health_and_index():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    r2 = client.get("/")
    assert r2.status_code == 200
    assert "SQL SLM Workbench" in r2.text


def test_databases_and_sandbox_execute():
    r = client.get("/api/databases")
    assert r.status_code == 200
    dbs = r.json()["databases"]
    assert len(dbs) > 0
    db_id = dbs[0]["id"]

    # Valid read-only SELECT succeeds.
    ok = client.post("/api/execute", json={"db_id": db_id, "sql": "SELECT 1 AS ok"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["ok"] is True and body["read_only"] is True and body["rows"] == [[1]]

    # Destructive write is blocked.
    bad = client.post("/api/execute", json={"db_id": db_id, "sql": "DROP TABLE nonexistent"})
    assert bad.status_code == 200
    assert bad.json()["ok"] is False and bad.json()["read_only"] is False

    # Unknown DB id rejected cleanly (prevents path traversal).
    unk = client.post("/api/execute", json={"db_id": "../../etc/passwd", "sql": "SELECT 1"})
    assert unk.status_code == 404


def test_benchmarks_and_compare_endpoints():
    assert client.get("/api/benchmarks").status_code == 200
    assert client.get("/api/compare").status_code == 200
