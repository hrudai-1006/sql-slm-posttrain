import sqlite3

import pytest

from src.prompts import parse_sql
from src.verifiers.sandbox import clear_gold_cache, execute_sql, execution_accuracy
from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid


@pytest.fixture
def db(tmp_path):
    p = str(tmp_path / "t.sqlite")
    conn = sqlite3.connect(p)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, total REAL);
        INSERT INTO customers VALUES (1, 'Alice', 'London'), (2, 'Bob', 'Paris'), (3, 'Cara', 'London');
        INSERT INTO orders VALUES (1, 1, 'update', 10.1234567), (2, 1, 'completed', 20.0), (3, 2, 'cancelled', NULL);
        """
    )
    conn.commit()
    conn.close()
    clear_gold_cache()
    return p


def test_readonly_rejects_mutating_and_multi_stmt():
    assert not is_read_only("INSERT INTO customers VALUES (4,'d','Tokyo')")
    assert not is_read_only("UPDATE customers SET name='x'")
    assert not is_read_only("DELETE FROM customers WHERE id = 1")
    assert not is_read_only("DROP TABLE customers")
    assert not is_read_only("PRAGMA table_info(customers)")
    assert not is_read_only("ATTACH DATABASE 'foo.db' AS foo")
    assert not is_read_only("SELECT * FROM customers; DROP TABLE customers")
    assert not is_read_only("WITH x AS (SELECT 1) DELETE FROM customers")
    assert not is_read_only("REPLACE INTO customers VALUES (1,'x','y')")


def test_readonly_allows_select_with_string_literals_and_replace_fn():
    assert is_read_only("SELECT * FROM orders WHERE status = 'update'")
    assert is_read_only("SELECT * FROM orders WHERE status = 'delete';")
    assert is_read_only("SELECT REPLACE(name, 'a', 'o') FROM customers")
    assert is_read_only("WITH c AS (SELECT * FROM customers) SELECT * FROM c")


def test_syntax():
    assert syntax_valid("SELECT * FROM customers")
    assert syntax_valid("SELECT * FROM customers;")
    assert not syntax_valid("SELECT * FROM")


def test_execute_basic_and_subprocess(db):
    r = execute_sql(db, "SELECT COUNT(*) FROM customers")
    assert r["ok"] and r["rows"] == [[3]]
    rs = execute_sql(db, "SELECT COUNT(*) FROM customers", use_subprocess=True)
    assert rs["ok"] and rs["rows"] == [[3]]


def test_execute_rejects_write(db):
    r = execute_sql(db, "DELETE FROM customers")
    assert not r["ok"]


def test_timeout_infinite(db):
    r = execute_sql(
        db,
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt) SELECT SUM(x) FROM cnt",
        timeout=0.15,
    )
    assert not r["ok"] and "timeout" in r["error"].lower()


def test_ex_accuracy_and_float_tolerance(db):
    r = execution_accuracy("SELECT id FROM customers", "SELECT id FROM customers", db)
    assert r["ex"] == 1
    rf = execution_accuracy(
        "SELECT 10.1234568", "SELECT total FROM orders WHERE id = 1", db
    )
    assert rf["ex"] == 1


def test_ex_order_sensitive(db):
    r = execution_accuracy(
        "SELECT id FROM customers ORDER BY id DESC",
        "SELECT id FROM customers ORDER BY id DESC",
        db,
    )
    assert r["ex"] == 1
    r2 = execution_accuracy(
        "SELECT id FROM customers ORDER BY id ASC",
        "SELECT id FROM customers ORDER BY id DESC",
        db,
    )
    assert r2["ex"] == 0


def test_null_handling(db):
    r = execution_accuracy("SELECT total FROM orders", "SELECT total FROM orders", db)
    assert r["ex"] == 1


def test_schema_valid_aliases_cte_and_invalid():
    ddl = """
    CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
    CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, total REAL);
    """
    assert schema_valid("SELECT name, city FROM customers", ddl)
    assert schema_valid(
        "SELECT c.name, SUM(o.total) AS spend FROM customers c "
        "JOIN orders o ON c.id = o.customer_id GROUP BY c.name ORDER BY spend DESC",
        ddl,
    )
    assert schema_valid(
        "WITH s AS (SELECT customer_id, SUM(total) AS t FROM orders GROUP BY customer_id) "
        "SELECT c.name, s.t FROM customers c JOIN s ON c.id = s.customer_id",
        ddl,
    )
    assert not schema_valid("SELECT foo FROM customers", ddl)
    assert not schema_valid("SELECT c.nonexistent FROM customers c", ddl)
    assert not schema_valid("SELECT * FROM missing_table", ddl)
    # SQLite double-quoted string literal on RHS of comparison is valid, not a missing column.
    assert schema_valid('SELECT name FROM customers WHERE city = "London"', ddl)
    assert not schema_valid('SELECT "missing_col" FROM customers', ddl)


def test_parse_sql_strips_think_and_fences():
    assert parse_sql("<think>\nplan here\n</think>\n<sql>SELECT 1</sql>") == "SELECT 1"
    assert parse_sql("<sql>\n```sql\nSELECT 1\n```\n</sql>") == "SELECT 1"
    assert parse_sql("<sql>SELECT 1</sql><sql>SELECT 2</sql>") is None
