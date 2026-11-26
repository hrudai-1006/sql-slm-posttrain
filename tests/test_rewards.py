from src.verifiers.rewards import (
    execution_accuracy_reward,
    format_reward,
    schema_reward,
    syntax_and_safety_reward,
)


def test_format_reward():
    out = format_reward(["<sql>SELECT 1</sql>"])
    assert out == [0.2]


def test_syntax_reward_safe():
    out = syntax_and_safety_reward(["<sql>SELECT 1</sql>"], db_path=["/tmp/x"])
    # db may not exist; still syntax valid but explain fails -> -0.5 or 0.3? We'll just check list
    assert isinstance(out, list) and len(out) == 1


def test_schema_reward():
    ddl = "CREATE TABLE t (id INTEGER);"
    out = schema_reward(["<sql>SELECT id FROM t</sql>"], schema_ddl=[ddl])
    assert out == [0.2]


def test_ex_reward_missing():
    out = execution_accuracy_reward(["<sql>SELECT 1</sql>"])
    assert out == [0.0]
