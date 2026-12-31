from src.verifiers.rewards import (
    execution_accuracy_reward,
    format_reward,
    schema_reward,
    syntax_and_safety_reward,
)


def test_format_reward():
    assert format_reward(["<sql>SELECT 1</sql>"]) == [0.2]
    assert format_reward(["SELECT 1"]) == [0.0]
    assert format_reward(["<think>hi</think><sql>SELECT 1</sql>"]) == [0.2]


def test_syntax_reward_safe_and_unsafe():
    assert syntax_and_safety_reward(["<sql>SELECT 1</sql>"]) == [0.3]
    assert syntax_and_safety_reward(["<sql>DROP TABLE t</sql>"]) == [-0.5]
    assert syntax_and_safety_reward(["SELECT 1"]) == [-0.5]


def test_schema_reward_with_alias():
    ddl = """
    CREATE TABLE users (id INTEGER, name TEXT);
    CREATE TABLE events (id INTEGER, user_id INTEGER, kind TEXT);
    """
    assert schema_reward(
        ["<sql>SELECT u.name, COUNT(*) FROM users u JOIN events e ON u.id = e.user_id GROUP BY u.name</sql>"],
        schema_ddl=[ddl],
    ) == [0.2]
    assert schema_reward(["<sql>SELECT u.bogus FROM users u</sql>"], schema_ddl=[ddl]) == [0.0]


def test_ex_reward_missing():
    assert execution_accuracy_reward(["<sql>SELECT 1</sql>"]) == [0.0]
