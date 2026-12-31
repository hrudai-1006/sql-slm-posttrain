from src.data.alias_canonicalize import canonicalize_sql


def test_canonicalize_simple_join():
    raw = "SELECT T1.name, T2.city FROM users AS T1 JOIN addresses AS T2 ON T1.id = T2.user_id"
    out, changed = canonicalize_sql(raw)
    assert changed is True
    assert "T1" not in out and "T2" not in out
    assert "users.name" in out and "addresses.city" in out


def test_canonicalize_self_join():
    raw = "SELECT T1.name, T2.name FROM cities AS T1 JOIN cities AS T2 ON T1.id = T2.parent_id"
    out, changed = canonicalize_sql(raw)
    assert changed is True
    assert "cities_1.name" in out and "cities_2.name" in out


def test_canonicalize_leaves_clean_sql_unchanged():
    raw = "SELECT COUNT(*) FROM singer"
    out, changed = canonicalize_sql(raw)
    assert changed is False
    assert out == raw
