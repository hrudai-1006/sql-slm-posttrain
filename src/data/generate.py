"""Synthetic SQLite DB + execution-verified QA generator."""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import uuid

SEED = 42

TRAIN_DOMAINS = ["ecommerce", "healthcare", "logistics", "fintech", "saas"]
TEST_DOMAINS = ["retail", "education", "travel"]
DOMAINS = TRAIN_DOMAINS + TEST_DOMAINS

CITIES = ["New York", "London", "Tokyo", "Berlin", "Paris", "Sydney", "Toronto", "Mumbai"]
STATUSES = ["completed", "pending", "cancelled", "shipped"]
CATEGORIES = ["electronics", "clothing", "food", "books", "toys"]
SPECIALTIES = ["cardiology", "neurology", "pediatrics", "orthopedics"]
DEPARTMENTS = ["ER", "ICU", "OPD"]
DIAGNOSES = ["flu", "diabetes", "hypertension", "asthma", "fracture"]
DRUGS = ["aspirin", "metformin", "lisinopril", "albuterol"]
ACCT_TYPES = ["checking", "savings", "credit"]
TXN_TYPES = ["debit", "credit"]
MERCHANTS = ["Amazon", "Starbucks", "Uber", "Netflix", "Walmart"]
PLANS = ["free", "pro", "enterprise"]
EVENT_TYPES = ["login", "purchase", "upgrade", "cancel"]
LOAN_STATUS = ["active", "paid", "defaulted"]


def set_seed(seed: int):
    random.seed(seed)


DDL = {
    "ecommerce": """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT, city TEXT, signup_date TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL, stock INTEGER);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT, total REAL);
CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL);
""",
    "healthcare": """
CREATE TABLE patients (id INTEGER PRIMARY KEY, name TEXT, dob TEXT, gender TEXT, city TEXT);
CREATE TABLE doctors (id INTEGER PRIMARY KEY, name TEXT, specialty TEXT, department TEXT);
CREATE TABLE visits (id INTEGER PRIMARY KEY, patient_id INTEGER, doctor_id INTEGER, visit_date TEXT, diagnosis TEXT, cost REAL);
CREATE TABLE medications (id INTEGER PRIMARY KEY, visit_id INTEGER, drug TEXT, dosage TEXT, price REAL);
""",
    "logistics": """
CREATE TABLE warehouses (id INTEGER PRIMARY KEY, name TEXT, city TEXT, capacity INTEGER);
CREATE TABLE drivers (id INTEGER PRIMARY KEY, name TEXT, license TEXT, warehouse_id INTEGER);
CREATE TABLE shipments (id INTEGER PRIMARY KEY, origin_wh INTEGER, dest_wh INTEGER, ship_date TEXT, status TEXT, weight REAL);
CREATE TABLE routes (id INTEGER PRIMARY KEY, shipment_id INTEGER, driver_id INTEGER, distance_km REAL, eta_hours REAL);
""",
    "fintech": """
CREATE TABLE accounts (id INTEGER PRIMARY KEY, user_name TEXT, account_type TEXT, balance REAL, opened_date TEXT);
CREATE TABLE transactions (id INTEGER PRIMARY KEY, account_id INTEGER, txn_date TEXT, amount REAL, txn_type TEXT, merchant TEXT);
CREATE TABLE loans (id INTEGER PRIMARY KEY, account_id INTEGER, principal REAL, interest_rate REAL, start_date TEXT, status TEXT);
""",
    "saas": """
CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT, plan TEXT, signup_date TEXT);
CREATE TABLE events (id INTEGER PRIMARY KEY, user_id INTEGER, event_type TEXT, event_date TEXT, revenue REAL);
CREATE TABLE subscriptions (id INTEGER PRIMARY KEY, user_id INTEGER, plan TEXT, start_date TEXT, end_date TEXT, mrr REAL);
""",
    "retail": """
CREATE TABLE stores (id INTEGER PRIMARY KEY, name TEXT, city TEXT, region TEXT);
CREATE TABLE items (id INTEGER PRIMARY KEY, store_id INTEGER, sku TEXT, price REAL, stock INTEGER);
CREATE TABLE sales (id INTEGER PRIMARY KEY, store_id INTEGER, item_id INTEGER, sale_date TEXT, quantity INTEGER, revenue REAL);
""",
    "education": """
CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, city TEXT, type TEXT);
CREATE TABLE students (id INTEGER PRIMARY KEY, school_id INTEGER, name TEXT, grade INTEGER, enrolled_date TEXT);
CREATE TABLE courses (id INTEGER PRIMARY KEY, school_id INTEGER, title TEXT, credits INTEGER);
CREATE TABLE enrollments (id INTEGER PRIMARY KEY, student_id INTEGER, course_id INTEGER, score REAL, term TEXT);
""",
    "travel": """
CREATE TABLE cities (id INTEGER PRIMARY KEY, name TEXT, country TEXT, population INTEGER);
CREATE TABLE flights (id INTEGER PRIMARY KEY, origin_city INTEGER, dest_city INTEGER, flight_date TEXT, price REAL, seats INTEGER);
CREATE TABLE bookings (id INTEGER PRIMARY KEY, flight_id INTEGER, passenger TEXT, booking_date TEXT, price_paid REAL);
""",
}

META = {
    "ecommerce": {
        "tables": ["customers", "products", "orders", "order_items"],
        "numeric": {
            "products": ["price", "stock"],
            "orders": ["total"],
            "order_items": ["quantity", "unit_price"],
        },
        "text": {
            "customers": ["name", "city"],
            "products": ["name", "category"],
            "orders": ["status"],
        },
        "joins": [
            ("customers c", "orders o", "c.id=o.customer_id"),
            ("products p", "order_items oi", "p.id=oi.product_id"),
            ("orders o", "order_items oi", "o.id=oi.order_id"),
        ],
    },
    "healthcare": {
        "tables": ["patients", "doctors", "visits", "medications"],
        "numeric": {"visits": ["cost"], "medications": ["price"]},
        "text": {
            "patients": ["name", "gender", "city"],
            "doctors": ["name", "specialty", "department"],
            "visits": ["diagnosis"],
        },
        "joins": [
            ("patients p", "visits v", "p.id=v.patient_id"),
            ("doctors d", "visits v", "d.id=v.doctor_id"),
            ("visits v", "medications m", "v.id=m.visit_id"),
        ],
    },
    "logistics": {
        "tables": ["warehouses", "drivers", "shipments", "routes"],
        "numeric": {
            "shipments": ["weight"],
            "routes": ["distance_km", "eta_hours"],
            "warehouses": ["capacity"],
        },
        "text": {"warehouses": ["name", "city"], "drivers": ["name"], "shipments": ["status"]},
        "joins": [
            ("warehouses w", "drivers d", "w.id=d.warehouse_id"),
            ("warehouses w", "shipments s", "w.id=s.origin_wh"),
            ("shipments s", "routes r", "s.id=r.shipment_id"),
        ],
    },
    "fintech": {
        "tables": ["accounts", "transactions", "loans"],
        "numeric": {
            "accounts": ["balance"],
            "transactions": ["amount"],
            "loans": ["principal", "interest_rate"],
        },
        "text": {
            "accounts": ["user_name", "account_type"],
            "transactions": ["txn_type", "merchant"],
            "loans": ["status"],
        },
        "joins": [
            ("accounts a", "transactions t", "a.id=t.account_id"),
            ("accounts a", "loans l", "a.id=l.account_id"),
        ],
    },
    "saas": {
        "tables": ["users", "events", "subscriptions"],
        "numeric": {"events": ["revenue"], "subscriptions": ["mrr"]},
        "text": {"users": ["name", "plan"], "events": ["event_type"], "subscriptions": ["plan"]},
        "joins": [
            ("users u", "events e", "u.id=e.user_id"),
            ("users u", "subscriptions s", "u.id=s.user_id"),
        ],
    },
    "retail": {
        "tables": ["stores", "items", "sales"],
        "numeric": {"items": ["price", "stock"], "sales": ["quantity", "revenue"]},
        "text": {"stores": ["name", "city", "region"], "items": ["sku"], "sales": []},
        "joins": [
            ("stores s", "items i", "s.id=i.store_id"),
            ("stores s", "sales sa", "s.id=sa.store_id"),
            ("items i", "sales sa", "i.id=sa.item_id"),
        ],
    },
    "education": {
        "tables": ["schools", "students", "courses", "enrollments"],
        "numeric": {"students": ["grade"], "courses": ["credits"], "enrollments": ["score"]},
        "text": {
            "schools": ["name", "city", "type"],
            "students": ["name"],
            "courses": ["title"],
            "enrollments": ["term"],
        },
        "joins": [
            ("schools sc", "students st", "sc.id=st.school_id"),
            ("schools sc", "courses c", "sc.id=c.school_id"),
            ("students st", "enrollments e", "st.id=e.student_id"),
            ("courses c", "enrollments e", "c.id=e.course_id"),
        ],
    },
    "travel": {
        "tables": ["cities", "flights", "bookings"],
        "numeric": {
            "cities": ["population"],
            "flights": ["price", "seats"],
            "bookings": ["price_paid"],
        },
        "text": {"cities": ["name", "country"], "flights": [], "bookings": ["passenger"]},
        "joins": [
            ("cities c", "flights f", "c.id=f.origin_city"),
            ("cities c2", "flights f", "c2.id=f.dest_city"),
            ("flights f", "bookings b", "f.id=b.flight_id"),
        ],
    },
}


def create_db(path, ddl):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(ddl)
    conn.commit()
    return conn


def populate(conn, domain, rng):
    if domain == "ecommerce":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO customers VALUES (?,?,?,?,?)",
                (
                    i,
                    f"cust{i}",
                    f"c{i}@x.com",
                    rng.choice(CITIES),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                ),
            )
        for i in range(1, 21):
            conn.execute(
                "INSERT INTO products VALUES (?,?,?,?,?)",
                (
                    i,
                    f"prod{i}",
                    rng.choice(CATEGORIES),
                    round(rng.uniform(5, 500), 2),
                    rng.randint(0, 100),
                ),
            )
        for i in range(1, 61):
            cid = rng.randint(1, 40)
            conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?)",
                (
                    i,
                    cid,
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.choice(STATUSES),
                    round(rng.uniform(10, 1000), 2),
                ),
            )
        for i in range(1, 121):
            conn.execute(
                "INSERT INTO order_items VALUES (?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 60),
                    rng.randint(1, 20),
                    rng.randint(1, 5),
                    round(rng.uniform(5, 500), 2),
                ),
            )
    elif domain == "healthcare":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO patients VALUES (?,?,?,?,?)",
                (
                    i,
                    f"pat{i}",
                    f"19{rng.randint(60, 99)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.choice(["M", "F"]),
                    rng.choice(CITIES),
                ),
            )
        for i in range(1, 11):
            conn.execute(
                "INSERT INTO doctors VALUES (?,?,?,?)",
                (i, f"doc{i}", rng.choice(SPECIALTIES), rng.choice(DEPARTMENTS)),
            )
        for i in range(1, 81):
            conn.execute(
                "INSERT INTO visits VALUES (?,?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 40),
                    rng.randint(1, 10),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.choice(DIAGNOSES),
                    round(rng.uniform(50, 1000), 2),
                ),
            )
        for i in range(1, 101):
            conn.execute(
                "INSERT INTO medications VALUES (?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 80),
                    rng.choice(DRUGS),
                    rng.choice(["10mg", "20mg", "50mg"]),
                    round(rng.uniform(5, 100), 2),
                ),
            )
    elif domain == "logistics":
        for i in range(1, 9):
            conn.execute(
                "INSERT INTO warehouses VALUES (?,?,?,?)",
                (i, f"wh{i}", rng.choice(CITIES), rng.randint(1000, 10000)),
            )
        for i in range(1, 16):
            conn.execute(
                "INSERT INTO drivers VALUES (?,?,?,?)", (i, f"drv{i}", f"LIC{i}", rng.randint(1, 8))
            )
        for i in range(1, 51):
            o = rng.randint(1, 8)
            d = rng.randint(1, 8)
            conn.execute(
                "INSERT INTO shipments VALUES (?,?,?,?,?,?)",
                (
                    i,
                    o,
                    d,
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.choice(STATUSES),
                    round(rng.uniform(10, 5000), 2),
                ),
            )
        for i in range(1, 51):
            conn.execute(
                "INSERT INTO routes VALUES (?,?,?,?,?)",
                (
                    i,
                    i,
                    rng.randint(1, 15),
                    round(rng.uniform(10, 2000), 2),
                    round(rng.uniform(1, 48), 2),
                ),
            )
    elif domain == "fintech":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO accounts VALUES (?,?,?,?,?)",
                (
                    i,
                    f"user{i}",
                    rng.choice(ACCT_TYPES),
                    round(rng.uniform(0, 100000), 2),
                    f"2023-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                ),
            )
        for i in range(1, 121):
            conn.execute(
                "INSERT INTO transactions VALUES (?,?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 40),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    round(rng.uniform(1, 5000), 2),
                    rng.choice(TXN_TYPES),
                    rng.choice(MERCHANTS),
                ),
            )
        for i in range(1, 21):
            conn.execute(
                "INSERT INTO loans VALUES (?,?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 40),
                    round(rng.uniform(1000, 50000), 2),
                    round(rng.uniform(0.03, 0.15), 4),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.choice(LOAN_STATUS),
                ),
            )
    elif domain == "saas":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO users VALUES (?,?,?,?,?)",
                (
                    i,
                    f"user{i}",
                    f"u{i}@x.com",
                    rng.choice(PLANS),
                    f"2023-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                ),
            )
        for i in range(1, 151):
            conn.execute(
                "INSERT INTO events VALUES (?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 40),
                    rng.choice(EVENT_TYPES),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    round(rng.uniform(0, 500), 2),
                ),
            )
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO subscriptions VALUES (?,?,?,?,?,?)",
                (
                    i,
                    i,
                    rng.choice(PLANS),
                    f"2024-{rng.randint(1, 6):02d}-{rng.randint(1, 28):02d}",
                    f"2024-{rng.randint(7, 12):02d}-{rng.randint(1, 28):02d}",
                    round(rng.uniform(10, 500), 2),
                ),
            )
    elif domain == "retail":
        for i in range(1, 9):
            conn.execute(
                "INSERT INTO stores VALUES (?,?,?,?)",
                (
                    i,
                    f"store{i}",
                    rng.choice(CITIES),
                    rng.choice(["North", "South", "East", "West"]),
                ),
            )
        for i in range(1, 21):
            conn.execute(
                "INSERT INTO items VALUES (?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 8),
                    f"SKU{i}",
                    round(rng.uniform(1, 100), 2),
                    rng.randint(0, 200),
                ),
            )
        for i in range(1, 61):
            conn.execute(
                "INSERT INTO sales VALUES (?,?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 8),
                    rng.randint(1, 20),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    rng.randint(1, 10),
                    round(rng.uniform(5, 500), 2),
                ),
            )
    elif domain == "education":
        for i in range(1, 7):
            conn.execute(
                "INSERT INTO schools VALUES (?,?,?,?)",
                (i, f"school{i}", rng.choice(CITIES), rng.choice(["public", "private"])),
            )
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO students VALUES (?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 6),
                    f"stu{i}",
                    rng.randint(1, 12),
                    f"2023-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                ),
            )
        for i in range(1, 16):
            conn.execute(
                "INSERT INTO courses VALUES (?,?,?,?)",
                (i, rng.randint(1, 6), f"course{i}", rng.randint(1, 4)),
            )
        for i in range(1, 81):
            conn.execute(
                "INSERT INTO enrollments VALUES (?,?,?,?)".replace(
                    "VALUES (?,?,?,?)", "VALUES (?,?,?,?,?)"
                ),
                (
                    i,
                    rng.randint(1, 40),
                    rng.randint(1, 15),
                    round(rng.uniform(50, 100), 2),
                    rng.choice(["fall", "spring"]),
                ),
            )
    elif domain == "travel":
        for i in range(1, 9):
            conn.execute(
                "INSERT INTO cities VALUES (?,?,?,?)",
                (
                    i,
                    f"city{i}",
                    rng.choice(["USA", "UK", "Japan", "Germany"]),
                    rng.randint(100000, 10000000),
                ),
            )
        for i in range(1, 31):
            conn.execute(
                "INSERT INTO flights VALUES (?,?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 8),
                    rng.randint(1, 8),
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    round(rng.uniform(50, 1000), 2),
                    rng.randint(50, 300),
                ),
            )
        for i in range(1, 61):
            conn.execute(
                "INSERT INTO bookings VALUES (?,?,?,?,?)",
                (
                    i,
                    rng.randint(1, 30),
                    f"pass{i}",
                    f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                    round(rng.uniform(50, 1000), 2),
                ),
            )
    conn.commit()


def sample_rows_text(conn, max_rows=3):
    parts = []
    cur = conn.cursor()
    tables = [
        r[0]
        for r in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    ]
    for t in tables:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
        rows = cur.execute(f"SELECT * FROM {t} LIMIT {max_rows}").fetchall()
        parts.append(f"-- {t}({', '.join(cols)})")
        for row in rows:
            parts.append(str(row))
    return "\n".join(parts)


def ddl_for(domain):
    return DDL[domain].strip()


def one_query(domain, conn, rng):
    m = META[domain]
    tables = m["tables"]
    builders = [
        "count",
        "distinct",
        "agg",
        "topk",
        "filter_text",
        "filter_num",
        "groupby",
        "having",
        "join_agg",
        "subquery_avg",
        "window",
        "cte",
        "left_join_null",
        "in_list",
        "between_num",
        "order_limit",
        "join_select",
        "join_group",
        "two_agg",
        "case_expr",
        "coalesce",
        "date_filter",
        "numeric_expr",
        "correlated",
        "union_all",
        "intersect_q",
        "multi_where",
        "multi_group",
        "str_func",
        "date_strftime",
        "three_join",
        "subquery_in",
        "not_in",
        "exists_q",
        "agg_filter",
        "order_multi",
        "limit_offset",
        "distinct_multi",
        "case_agg",
        "nullif_q",
        "arith_where",
        "like_q",
        "between_date",
        "rand_select",
        "rand_where",
        "rand_group",
        "rand_join",
        "rand_order",
    ]
    b = rng.choice(builders)
    if b == "count":
        t = rng.choice(tables)
        return (f"How many rows in {t}?", f"SELECT COUNT(*) FROM {t}")
    if b == "distinct":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        c = rng.choice(cols)
        return (f"List distinct {c} from {t}.", f"SELECT DISTINCT {c} FROM {t}")
    if b == "agg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        c = rng.choice(nums)
        agg = rng.choice(["AVG", "SUM", "MIN", "MAX"])
        return (f"What is the {agg.lower()} of {c} in {t}?", f"SELECT {agg}({c}) FROM {t}")
    if b == "topk":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        sortc = rng.choice(m["numeric"].get(t, cols))
        k = rng.choice([3, 5, 10])
        sel = ", ".join(rng.sample(cols, min(2, len(cols))))
        return (
            f"Show top {k} {t} by {sortc}.",
            f"SELECT {sel} FROM {t} ORDER BY {sortc} DESC LIMIT {k}",
        )
    if b == "filter_text":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        try:
            vals = [
                r[0]
                for r in conn.execute(f"SELECT DISTINCT {c} FROM {t} LIMIT 20").fetchall()
                if r[0] is not None
            ]
        except Exception:
            return None
        if not vals:
            return None
        v = rng.choice(vals)
        vsql = "'" + str(v).replace("'", "''") + "'"
        return (f"Find {t} where {c} = {v}.", f"SELECT * FROM {t} WHERE {c} = {vsql}")
    if b == "filter_num":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        c = rng.choice(nums)
        op = rng.choice([">", "<", ">="])
        thr = rng.choice([10, 50, 100, 500, 1000])
        return (f"Find {t} where {c} {op} {thr}.", f"SELECT * FROM {t} WHERE {c} {op} {thr}")
    if b == "groupby":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        agg = rng.choice(["COUNT(*)", "SUM(" + n + ")", "AVG(" + n + ")"])
        return (f"Group {t} by {g} with {agg}.", f"SELECT {g}, {agg} FROM {t} GROUP BY {g}")
    if b == "having":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        g = rng.choice(txts)
        thr = rng.choice([1, 2, 3, 5])
        return (
            f"Groups in {t} with more than {thr} rows.",
            f"SELECT {g}, COUNT(*) FROM {t} GROUP BY {g} HAVING COUNT(*) > {thr}",
        )
    if b == "join_agg":
        j = rng.choice(m["joins"])
        a, bt, cond = j
        btname = bt.split()[0]
        nums = m["numeric"].get(btname, [])
        if not nums:
            nums = m["numeric"].get(a.split()[0], [])
        if not nums:
            return None
        n = rng.choice(nums)
        alias_a = a.split()[-1]
        alias_b = bt.split()[-1]
        txts = m["text"].get(a.split()[0], [])
        g = rng.choice(txts) if txts else None
        if g:
            return (
                f"Aggregate {n} by {g} via join.",
                f"SELECT {alias_a}.{g}, SUM({alias_b}.{n}) FROM {a} JOIN {bt} ON {cond} GROUP BY {alias_a}.{g}",
            )
        return (f"Total {n} via join.", f"SELECT SUM({alias_b}.{n}) FROM {a} JOIN {bt} ON {cond}")
    if b == "subquery_avg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        return (
            f"{t} with {n} above average.",
            f"SELECT * FROM {t} WHERE {n} > (SELECT AVG({n}) FROM {t})",
        )
    if b == "window":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        return (f"Rank {t} by {n}.", f"SELECT *, RANK() OVER (ORDER BY {n} DESC) AS rnk FROM {t}")
    if b == "cte":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        return (
            f"CTE aggregate for {t}.",
            f"WITH s AS (SELECT {g}, SUM({n}) AS total FROM {t} GROUP BY {g}) SELECT * FROM s ORDER BY total DESC",
        )
    if b == "left_join_null":
        if domain == "ecommerce":
            return (
                "Products never ordered.",
                "SELECT p.name FROM products p LEFT JOIN order_items oi ON p.id = oi.product_id WHERE oi.id IS NULL",
            )
        if domain == "healthcare":
            return (
                "Doctors with no visits.",
                "SELECT d.name FROM doctors d LEFT JOIN visits v ON d.id = v.doctor_id WHERE v.id IS NULL",
            )
        if domain == "logistics":
            return (
                "Warehouses with no drivers.",
                "SELECT w.name FROM warehouses w LEFT JOIN drivers d ON w.id = d.warehouse_id WHERE d.id IS NULL",
            )
        if domain == "fintech":
            return (
                "Accounts with no loans.",
                "SELECT a.user_name FROM accounts a LEFT JOIN loans l ON a.id = l.account_id WHERE l.id IS NULL",
            )
        if domain == "saas":
            return (
                "Users with no subscriptions.",
                "SELECT u.name FROM users u LEFT JOIN subscriptions s ON u.id = s.user_id WHERE s.id IS NULL",
            )
    if b == "in_list":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        try:
            vals = [
                r[0]
                for r in conn.execute(f"SELECT DISTINCT {c} FROM {t} LIMIT 10").fetchall()
                if r[0] is not None
            ]
        except Exception:
            return None
        if len(vals) < 2:
            return None
        pick = rng.sample(vals, min(3, len(vals)))
        vsql = ", ".join("'" + str(v).replace("'", "''") + "'" for v in pick)
        return (f"{t} where {c} in list.", f"SELECT * FROM {t} WHERE {c} IN ({vsql})")
    if b == "between_num":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        c = rng.choice(nums)
        lo, hi = sorted(rng.sample([10, 50, 100, 200, 500, 1000], 2))
        return (
            f"{t} with {c} between {lo} and {hi}.",
            f"SELECT * FROM {t} WHERE {c} BETWEEN {lo} AND {hi}",
        )
    if b == "order_limit":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        c = rng.choice(cols)
        k = rng.choice([5, 10])
        direction = rng.choice(["ASC", "DESC"])
        return (
            f"List {t} ordered by {c}.",
            f"SELECT * FROM {t} ORDER BY {c} {direction} LIMIT {k}",
        )
    if b == "join_select":
        j = rng.choice(m["joins"])
        a, bt, cond = j
        acols = m["text"].get(a.split()[0], []) + m["numeric"].get(a.split()[0], [])
        bcols = m["text"].get(bt.split()[0], []) + m["numeric"].get(bt.split()[0], [])
        if not acols or not bcols:
            return None
        ca = rng.choice(acols)
        cb = rng.choice(bcols)
        return (
            f"Join {a.split()[0]} and {bt.split()[0]}.",
            f"SELECT {a.split()[-1]}.{ca}, {bt.split()[-1]}.{cb} FROM {a} JOIN {bt} ON {cond}",
        )
    if b == "join_group":
        j = rng.choice(m["joins"])
        a, bt, cond = j
        aname = a.split()[0]
        bname = bt.split()[0]
        txts = m["text"].get(aname, [])
        nums = m["numeric"].get(bname, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        alias_a = a.split()[-1]
        alias_b = bt.split()[-1]
        return (
            f"Group joined by {g}.",
            f"SELECT {alias_a}.{g}, SUM({alias_b}.{n}) FROM {a} JOIN {bt} ON {cond} GROUP BY {alias_a}.{g}",
        )
    if b == "two_agg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if len(nums) < 1:
            return None
        n = rng.choice(nums)
        return (f"Count and avg {n} for {t}.", f"SELECT COUNT(*), AVG({n}) FROM {t}")
    if b == "case_expr":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        thr = rng.choice([50, 100, 200])
        return (
            f"Case bucket for {n}.",
            f"SELECT {n}, CASE WHEN {n} > {thr} THEN 'high' ELSE 'low' END AS bucket FROM {t}",
        )
    if b == "coalesce":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        c = rng.choice(cols)
        return (f"Coalesce {c}.", f"SELECT coalesce({c}, 0) FROM {t}")
    if b == "date_filter":
        t = rng.choice(tables)
        # find a date-ish col
        datecols = [c for c in (m["text"].get(t, [])) if "date" in c]
        if not datecols:
            # fallback any table with date col
            for tt in tables:
                datecols = [c for c in (m["text"].get(tt, [])) if "date" in c]
                if datecols:
                    t = tt
                    break
        if not datecols:
            return None
        c = rng.choice(datecols)
        return (f"Filter {t} after 2024-06.", f"SELECT * FROM {t} WHERE {c} > '2024-06-01'")
    if b == "numeric_expr":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if len(nums) < 1:
            return None
        n = rng.choice(nums)
        return (f"Compute {n}*2.", f"SELECT {n}, {n} * 2 AS doubled FROM {t}")
    if b == "correlated":
        if domain == "ecommerce":
            return (
                "Customers above avg spend.",
                "SELECT c.name FROM customers c WHERE (SELECT SUM(o.total) FROM orders o WHERE o.customer_id=c.id) > (SELECT AVG(total) FROM orders)",
            )
        if domain == "saas":
            return (
                "Users above avg revenue.",
                "SELECT u.name FROM users u WHERE (SELECT SUM(e.revenue) FROM events e WHERE e.user_id=u.id) > (SELECT AVG(revenue) FROM events)",
            )
        return None
    if b == "union_all":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        return (f"Union distinct {c}.", f"SELECT {c} FROM {t} UNION SELECT {c} FROM {t}")
    if b == "intersect_q":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        thr = rng.choice([50, 100])
        return (
            "Intersect high values.",
            f"SELECT {n} FROM {t} WHERE {n} > {thr} INTERSECT SELECT {n} FROM {t} WHERE {n} < 1000",
        )
    # new builders
    if b == "multi_where":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        c1 = rng.choice(txts)
        c2 = rng.choice(nums)
        try:
            vals = [
                r[0]
                for r in conn.execute(f"SELECT DISTINCT {c1} FROM {t} LIMIT 10").fetchall()
                if r[0] is not None
            ]
        except Exception:
            return None
        if not vals:
            return None
        v = rng.choice(vals)
        vsql = "'" + str(v).replace("'", "''") + "'"
        thr = rng.choice([50, 100, 200])
        return (f"Multi where {t}.", f"SELECT * FROM {t} WHERE {c1} = {vsql} AND {c2} > {thr}")
    if b == "multi_group":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if len(txts) < 2 or not nums:
            return None
        g1, g2 = rng.sample(txts, 2)
        n = rng.choice(nums)
        return ("Group by two cols.", f"SELECT {g1}, {g2}, SUM({n}) FROM {t} GROUP BY {g1}, {g2}")
    if b == "str_func":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        func = rng.choice(["UPPER", "LOWER", "LENGTH"])
        return (f"String func on {c}.", f"SELECT {func}({c}) FROM {t}")
    if b == "date_strftime":
        t = rng.choice(tables)
        datecols = [c for c in m["text"].get(t, []) if "date" in c]
        if not datecols:
            for tt in tables:
                datecols = [c for c in m["text"].get(tt, []) if "date" in c]
                if datecols:
                    t = tt
                    break
        if not datecols:
            return None
        c = rng.choice(datecols)
        return ("Extract month.", f"SELECT strftime('%m', {c}) AS m, COUNT(*) FROM {t} GROUP BY m")
    if b == "three_join":
        if domain != "ecommerce":
            return None
        return (
            "Three table join.",
            "SELECT c.name, p.name, oi.quantity FROM customers c JOIN orders o ON c.id=o.customer_id JOIN order_items oi ON o.id=oi.order_id JOIN products p ON p.id=oi.product_id",
        )
    if b == "subquery_in":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        thr = rng.choice([50, 100, 200])
        return (
            "Subquery in.",
            f"SELECT * FROM {t} WHERE {n} IN (SELECT {n} FROM {t} WHERE {n} > {thr})",
        )
    if b == "not_in":
        if domain == "ecommerce":
            return (
                "Products not in any order.",
                "SELECT name FROM products WHERE id NOT IN (SELECT product_id FROM order_items)",
            )
        if domain == "healthcare":
            return (
                "Patients with no visits.",
                "SELECT name FROM patients WHERE id NOT IN (SELECT patient_id FROM visits)",
            )
        return None
    if b == "exists_q":
        if domain == "ecommerce":
            return (
                "Customers with orders.",
                "SELECT name FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id)",
            )
        if domain == "saas":
            return (
                "Users with events.",
                "SELECT name FROM users u WHERE EXISTS (SELECT 1 FROM events e WHERE e.user_id = u.id)",
            )
        return None
    if b == "agg_filter":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        thr = rng.choice([50, 100])
        return (
            "Having avg.",
            f"SELECT {g}, AVG({n}) FROM {t} GROUP BY {g} HAVING AVG({n}) > {thr}",
        )
    if b == "order_multi":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if len(cols) < 2:
            return None
        c1, c2 = rng.sample(cols, 2)
        return ("Order by two.", f"SELECT * FROM {t} ORDER BY {c1} ASC, {c2} DESC LIMIT 10")
    if b == "limit_offset":
        t = rng.choice(tables)
        k = rng.choice([5, 10])
        off = rng.choice([0, 5, 10])
        return ("Limit offset.", f"SELECT * FROM {t} LIMIT {k} OFFSET {off}")
    if b == "distinct_multi":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if len(txts) < 2:
            return None
        c1, c2 = rng.sample(txts, 2)
        return ("Distinct pair.", f"SELECT DISTINCT {c1}, {c2} FROM {t}")
    if b == "case_agg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        thr = rng.choice([50, 100])
        return (
            "Case agg.",
            f"SELECT SUM(CASE WHEN {n} > {thr} THEN 1 ELSE 0 END) AS high_count FROM {t}",
        )
    if b == "nullif_q":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        return ("Nullif.", f"SELECT NULLIF({n}, 0) FROM {t}")
    if b == "arith_where":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        return ("Arith where.", f"SELECT * FROM {t} WHERE {n} + 10 > 100")
    if b == "like_q":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        return ("Like filter.", f"SELECT * FROM {t} WHERE {c} LIKE '%a%'")
    if b == "between_date":
        t = rng.choice(tables)
        datecols = [c for c in m["text"].get(t, []) if "date" in c]
        if not datecols:
            for tt in tables:
                datecols = [c for c in m["text"].get(tt, []) if "date" in c]
                if datecols:
                    t = tt
                    break
        if not datecols:
            return None
        c = rng.choice(datecols)
        return (
            "Between dates.",
            f"SELECT * FROM {t} WHERE {c} BETWEEN '2024-01-01' AND '2024-12-31'",
        )
    if b == "rand_select":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        k = rng.randint(1, min(3, len(cols)))
        sel = ", ".join(rng.sample(cols, k))
        return (f"Select cols from {t}.", f"SELECT {sel} FROM {t}")
    if b == "rand_where":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        c = rng.choice(cols)
        if c in m["text"].get(t, []):
            try:
                vals = [
                    r[0]
                    for r in conn.execute(f"SELECT DISTINCT {c} FROM {t} LIMIT 20").fetchall()
                    if r[0] is not None
                ]
            except Exception:
                return None
            if not vals:
                return None
            v = rng.choice(vals)
            vsql = "'" + str(v).replace("'", "''") + "'"
            return (f"Filter {t}.", f"SELECT * FROM {t} WHERE {c} = {vsql}")
        else:
            thr = rng.choice([10, 25, 50, 75, 100, 200])
            op = rng.choice([">", "<", ">=", "<="])
            return (f"Filter {t}.", f"SELECT * FROM {t} WHERE {c} {op} {thr}")
    if b == "rand_group":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        agg = rng.choice(
            ["COUNT(*)", "SUM(" + n + ")", "AVG(" + n + ")", "MIN(" + n + ")", "MAX(" + n + ")"]
        )
        if rng.random() < 0.5:
            f" HAVING {agg.split('(')[0]}({n if '(' in agg else '*'}) > 1" if False else ""
        return (f"Group {t}.", f"SELECT {g}, {agg} FROM {t} GROUP BY {g}")
    if b == "rand_join":
        if not m["joins"]:
            return None
        j = rng.choice(m["joins"])
        a, bt, cond = j
        aname = a.split()[0]
        bname = bt.split()[0]
        acols = m["text"].get(aname, []) + m["numeric"].get(aname, [])
        bcols = m["text"].get(bname, []) + m["numeric"].get(bname, [])
        if not acols or not bcols:
            return None
        ca = rng.choice(acols)
        cb = rng.choice(bcols)
        alias_a = a.split()[-1]
        alias_b = bt.split()[-1]
        return (
            "Join select.",
            f"SELECT {alias_a}.{ca}, {alias_b}.{cb} FROM {a} JOIN {bt} ON {cond}",
        )
    if b == "rand_order":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        c = rng.choice(cols)
        direction = rng.choice(["ASC", "DESC"])
        k = rng.choice([3, 5, 8, 10, 15])
        return (f"Order {t}.", f"SELECT * FROM {t} ORDER BY {c} {direction} LIMIT {k}")
    return None


def gen_db_examples(domain, db_path, n_target, rng):
    conn = sqlite3.connect(db_path)
    valid = []
    seen = set()
    attempts = 0
    while len(valid) < n_target and attempts < n_target * 30:
        attempts += 1
        r = one_query(domain, conn, rng)
        if r is None:
            continue
        q, sql = r
        from src.verifiers.sql_checker import is_read_only, syntax_valid

        if not is_read_only(sql) or not syntax_valid(sql):
            continue
        try:
            _c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            _c.execute("PRAGMA query_only=ON")
            _c.execute(sql).fetchall()
            _c.close()
        except Exception:
            continue
        key = (q.strip().lower(), sql.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        valid.append((q, sql))
    conn.close()
    return valid


def make_split_dbs(out_dir, num, offset, rng, domains=None):
    if domains is None:
        domains = DOMAINS
    dbs = []
    for i in range(num):
        domain = domains[(offset + i) % len(domains)]
        db_id = f"{domain}_{offset + i}"
        path = os.path.join(out_dir, "dbs", f"{db_id}.sqlite")
        conn = create_db(path, ddl_for(domain))
        populate(conn, domain, rng)
        conn.commit()
        conn.close()
        dbs.append((db_id, domain, path))
    return dbs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    import yaml

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    rng = random.Random(seed)
    out = args.out
    os.makedirs(os.path.join(out, "dbs"), exist_ok=True)

    test_dbs = make_split_dbs(out, cfg["num_test_dbs"], 1000, rng, domains=TEST_DOMAINS)
    val_dbs = make_split_dbs(out, cfg["num_val_dbs"], 2000, rng, domains=TRAIN_DOMAINS)
    train_dbs = make_split_dbs(out, cfg["num_train_dbs"], 0, rng, domains=TRAIN_DOMAINS)

    def build_examples(db_list, per_db):
        recs = []
        for db_id, domain, path in db_list:
            exs = gen_db_examples(domain, path, per_db, rng)
            conn = sqlite3.connect(path)
            ddl = ddl_for(domain)
            sr = sample_rows_text(conn)
            conn.close()
            for _idx, (q, sql) in enumerate(exs):
                recs.append(
                    {
                        "id": str(uuid.uuid4()),
                        "db_id": db_id,
                        "domain": domain,
                        "db_path": os.path.relpath(path, start="."),
                        "schema_ddl": ddl,
                        "sample_rows": sr,
                        "question": q,
                        "sql": sql,
                    }
                )
        return recs

    test_recs = build_examples(test_dbs, cfg["examples_per_db_test"])
    val_recs = build_examples(val_dbs, cfg["examples_per_db_val"])
    train_recs = build_examples(train_dbs, cfg["examples_per_db_train"])

    # filter test leaks against train
    train_qs = {r["question"].strip().lower() for r in train_recs}
    train_sqls = {r["sql"].strip().lower() for r in train_recs}
    test_recs = [
        r
        for r in test_recs
        if r["question"].strip().lower() not in train_qs
        and r["sql"].strip().lower() not in train_sqls
    ]

    def is_hard(r):
        s = r["sql"].lower()
        score = 0
        if "join" in s:
            score += 1
        if "group by" in s:
            score += 1
        if "having" in s:
            score += 1
        if "over (" in s or "rank()" in s:
            score += 1
        if "with " in s:
            score += 1
        return score >= 1

    sft_recs = [r for r in train_recs if not is_hard(r)]
    grpo_recs = [r for r in train_recs if is_hard(r)]

    from src.data.filter_dedup import dedup_exact, dedup_minhash

    def dedup(recs):
        recs = dedup_exact(recs)
        recs = dedup_minhash(recs, threshold=cfg["dedup_jaccard"])
        return recs

    sft_recs = dedup(sft_recs)
    grpo_recs = dedup(grpo_recs)
    val_recs = dedup(val_recs)
    test_recs = dedup(test_recs)

    if len(sft_recs) + len(grpo_recs) > cfg["max_train_examples"]:
        sft_recs = sft_recs[: cfg["max_train_examples"] - len(grpo_recs)]

    os.makedirs(out, exist_ok=True)

    def dump(name, recs):
        with open(os.path.join(out, name), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    dump("train_sft.jsonl", sft_recs)
    dump("train_grpo.jsonl", grpo_recs)
    dump("val.jsonl", val_recs)
    dump("test.jsonl", test_recs)

    manifest = {
        "seed": seed,
        "train_dbs": [(d[0], d[1]) for d in train_dbs],
        "val_dbs": [(d[0], d[1]) for d in val_dbs],
        "test_dbs": [(d[0], d[1]) for d in test_dbs],
        "counts": {
            "sft": len(sft_recs),
            "grpo": len(grpo_recs),
            "val": len(val_recs),
            "test": len(test_recs),
        },
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
