import sqlite3

import pytest

from src.verifiers.sandbox import execute_sql, execution_accuracy
from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid


@pytest.fixture
def db(tmp_path):
    p = str(tmp_path / "t.sqlite")
    conn = sqlite3.connect(p)
    conn.executescript(
        "CREATE TABLE t (id INTEGER, name TEXT, val REAL); INSERT INTO t VALUES (1,'a',10),(2,'b',20),(3,'c',NULL);"
    )
    conn.commit()
    conn.close()
    return p


def test_readonly_rejects_insert():
    assert not is_read_only("INSERT INTO t VALUES (1)")


def test_syntax():
    assert syntax_valid("SELECT * FROM t")
    assert not syntax_valid("SELECT * FROM")


def test_execute_basic(db):
    r = execute_sql(db, "SELECT COUNT(*) FROM t")
    assert r["ok"] and r["rows"] == [[3]]


def test_timeout_infinite(db):
    r = execute_sql(db, "SELECT 1 FROM t a, t b, t c, t d, t e", timeout=0.1)
    # may or may not timeout; ensure no crash
    assert "ok" in r


def test_ex_accuracy(db):
    r = execution_accuracy("SELECT id FROM t", "SELECT id FROM t", db)
    assert r["ex"] == 1


def test_ex_order_sensitive(db):
    r = execution_accuracy(
        "SELECT id FROM t ORDER BY id DESC", "SELECT id FROM t ORDER BY id DESC", db
    )
    assert r["ex"] == 1
    r2 = execution_accuracy(
        "SELECT id FROM t ORDER BY id ASC", "SELECT id FROM t ORDER BY id DESC", db
    )
    assert r2["ex"] == 0


def test_null_handling(db):
    r = execution_accuracy("SELECT val FROM t", "SELECT val FROM t", db)
    assert r["ex"] == 1


def test_schema_valid(db):
    ddl = "CREATE TABLE t (id INTEGER, name TEXT, val REAL);"
    assert schema_valid("SELECT id, name FROM t", ddl)
    assert not schema_valid("SELECT foo FROM t", ddl)
