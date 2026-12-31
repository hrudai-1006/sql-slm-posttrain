"""Synthetic SQLite DB + unambiguous, execution-verified Text-to-SQL generator.

Every generated question explicitly names the required table(s), column(s),
filters/literal values, aggregations, grouping, sorting, limits, and buckets so
every example is genuinely solvable without hidden template parameters.
"""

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
COUNTRIES = ["USA", "UK", "Japan", "Germany"]
REGIONS = ["North", "South", "East", "West"]
SCHOOL_TYPES = ["public", "private"]
TERMS = ["fall", "spring"]


def set_seed(seed: int) -> None:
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
        "dates": {"customers": ["signup_date"], "orders": ["order_date"]},
        "joins": [
            ("customers", "c", "orders", "o", "c.id = o.customer_id"),
            ("products", "p", "order_items", "oi", "p.id = oi.product_id"),
            ("orders", "o", "order_items", "oi", "o.id = oi.order_id"),
        ],
        "anti_joins": [
            ("products", "p", "order_items", "oi", "p.id = oi.product_id", "oi.id", "name", "products that have never been ordered"),
            ("customers", "c", "orders", "o", "c.id = o.customer_id", "o.id", "name", "customers with no orders"),
        ],
        "exists_joins": [
            ("customers", "c", "orders", "o", "o.customer_id = c.id", "name", "customers who have placed at least one order"),
            ("products", "p", "order_items", "oi", "oi.product_id = p.id", "name", "products that appear in at least one order item"),
        ],
    },
    "healthcare": {
        "tables": ["patients", "doctors", "visits", "medications"],
        "numeric": {"visits": ["cost"], "medications": ["price"]},
        "text": {
            "patients": ["name", "gender", "city"],
            "doctors": ["name", "specialty", "department"],
            "visits": ["diagnosis"],
            "medications": ["drug", "dosage"],
        },
        "dates": {"patients": ["dob"], "visits": ["visit_date"]},
        "joins": [
            ("patients", "p", "visits", "v", "p.id = v.patient_id"),
            ("doctors", "d", "visits", "v", "d.id = v.doctor_id"),
            ("visits", "v", "medications", "m", "v.id = m.visit_id"),
        ],
        "anti_joins": [
            ("doctors", "d", "visits", "v", "d.id = v.doctor_id", "v.id", "name", "doctors with no visits"),
            ("patients", "p", "visits", "v", "p.id = v.patient_id", "v.id", "name", "patients with no visits"),
        ],
        "exists_joins": [
            ("patients", "p", "visits", "v", "v.patient_id = p.id", "name", "patients who have at least one visit"),
            ("doctors", "d", "visits", "v", "v.doctor_id = d.id", "name", "doctors who have at least one visit"),
        ],
    },
    "logistics": {
        "tables": ["warehouses", "drivers", "shipments", "routes"],
        "numeric": {
            "warehouses": ["capacity"],
            "shipments": ["weight"],
            "routes": ["distance_km", "eta_hours"],
        },
        "text": {
            "warehouses": ["name", "city"],
            "drivers": ["name", "license"],
            "shipments": ["status"],
        },
        "dates": {"shipments": ["ship_date"]},
        "joins": [
            ("warehouses", "w", "drivers", "d", "w.id = d.warehouse_id"),
            ("warehouses", "w", "shipments", "s", "w.id = s.origin_wh"),
            ("shipments", "s", "routes", "r", "s.id = r.shipment_id"),
            ("drivers", "d", "routes", "r", "d.id = r.driver_id"),
        ],
        "anti_joins": [
            ("warehouses", "w", "drivers", "d", "w.id = d.warehouse_id", "d.id", "name", "warehouses with no assigned drivers"),
            ("drivers", "d", "routes", "r", "d.id = r.driver_id", "r.id", "name", "drivers with no routes"),
        ],
        "exists_joins": [
            ("warehouses", "w", "shipments", "s", "s.origin_wh = w.id", "name", "warehouses that originated at least one shipment"),
            ("drivers", "d", "routes", "r", "r.driver_id = d.id", "name", "drivers who have at least one route"),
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
        "dates": {"accounts": ["opened_date"], "transactions": ["txn_date"], "loans": ["start_date"]},
        "joins": [
            ("accounts", "a", "transactions", "t", "a.id = t.account_id"),
            ("accounts", "a", "loans", "l", "a.id = l.account_id"),
        ],
        "anti_joins": [
            ("accounts", "a", "loans", "l", "a.id = l.account_id", "l.id", "user_name", "accounts with no loans"),
            ("accounts", "a", "transactions", "t", "a.id = t.account_id", "t.id", "user_name", "accounts with no transactions"),
        ],
        "exists_joins": [
            ("accounts", "a", "loans", "l", "l.account_id = a.id", "user_name", "accounts that have at least one loan"),
            ("accounts", "a", "transactions", "t", "t.account_id = a.id", "user_name", "accounts that have at least one transaction"),
        ],
    },
    "saas": {
        "tables": ["users", "events", "subscriptions"],
        "numeric": {"events": ["revenue"], "subscriptions": ["mrr"]},
        "text": {
            "users": ["name", "plan"],
            "events": ["event_type"],
            "subscriptions": ["plan"],
        },
        "dates": {
            "users": ["signup_date"],
            "events": ["event_date"],
            "subscriptions": ["start_date", "end_date"],
        },
        "joins": [
            ("users", "u", "events", "e", "u.id = e.user_id"),
            ("users", "u", "subscriptions", "s", "u.id = s.user_id"),
        ],
        "anti_joins": [
            ("users", "u", "subscriptions", "s", "u.id = s.user_id", "s.id", "name", "users with no subscriptions"),
            ("users", "u", "events", "e", "u.id = e.user_id", "e.id", "name", "users with no events"),
        ],
        "exists_joins": [
            ("users", "u", "events", "e", "e.user_id = u.id", "name", "users who have at least one event"),
            ("users", "u", "subscriptions", "s", "s.user_id = u.id", "name", "users who have a subscription"),
        ],
    },
    "retail": {
        "tables": ["stores", "items", "sales"],
        "numeric": {"items": ["price", "stock"], "sales": ["quantity", "revenue"]},
        "text": {"stores": ["name", "city", "region"], "items": ["sku"], "sales": []},
        "dates": {"sales": ["sale_date"]},
        "joins": [
            ("stores", "s", "items", "i", "s.id = i.store_id"),
            ("stores", "s", "sales", "sa", "s.id = sa.store_id"),
            ("items", "i", "sales", "sa", "i.id = sa.item_id"),
        ],
        "anti_joins": [
            ("items", "i", "sales", "sa", "i.id = sa.item_id", "sa.id", "sku", "items with no sales"),
            ("stores", "s", "sales", "sa", "s.id = sa.store_id", "sa.id", "name", "stores with no sales"),
        ],
        "exists_joins": [
            ("stores", "s", "sales", "sa", "sa.store_id = s.id", "name", "stores that recorded at least one sale"),
            ("items", "i", "sales", "sa", "sa.item_id = i.id", "sku", "items that have been sold at least once"),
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
        "dates": {"students": ["enrolled_date"]},
        "joins": [
            ("schools", "sc", "students", "st", "sc.id = st.school_id"),
            ("schools", "sc", "courses", "c", "sc.id = c.school_id"),
            ("students", "st", "enrollments", "e", "st.id = e.student_id"),
            ("courses", "c", "enrollments", "e", "c.id = e.course_id"),
        ],
        "anti_joins": [
            ("students", "st", "enrollments", "e", "st.id = e.student_id", "e.id", "name", "students with no enrollments"),
            ("courses", "c", "enrollments", "e", "c.id = e.course_id", "e.id", "title", "courses with no enrollments"),
        ],
        "exists_joins": [
            ("students", "st", "enrollments", "e", "e.student_id = st.id", "name", "students who are enrolled in at least one course"),
            ("courses", "c", "enrollments", "e", "e.course_id = c.id", "title", "courses that have at least one enrolled student"),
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
        "dates": {"flights": ["flight_date"], "bookings": ["booking_date"]},
        "joins": [
            ("cities", "c", "flights", "f", "c.id = f.origin_city"),
            ("flights", "f", "bookings", "b", "f.id = b.flight_id"),
        ],
        "anti_joins": [
            ("flights", "f", "bookings", "b", "f.id = b.flight_id", "b.id", "id", "flight IDs with no bookings"),
            ("cities", "c", "flights", "f", "c.id = f.origin_city", "f.id", "name", "cities with no departing flights"),
        ],
        "exists_joins": [
            ("cities", "c", "flights", "f", "f.origin_city = c.id", "name", "cities that have at least one departing flight"),
            ("flights", "f", "bookings", "b", "b.flight_id = f.id", "id", "flight IDs that have at least one booking"),
        ],
    },
}

NUMERIC_RANGE_THRESHOLDS = {
    "price": [20, 50, 100, 250, 400],
    "unit_price": [25, 100, 200, 350],
    "stock": [10, 25, 50, 75],
    "quantity": [1, 2, 3, 5],
    "total": [100, 250, 500, 750],
    "cost": [150, 300, 500, 750],
    "capacity": [2000, 4000, 6000, 8000],
    "weight": [500, 1000, 2500, 4000],
    "distance_km": [200, 500, 1000, 1500],
    "eta_hours": [6, 12, 24, 36],
    "balance": [10000, 25000, 50000, 75000],
    "amount": [250, 1000, 2500, 4000],
    "principal": [5000, 15000, 25000, 40000],
    "interest_rate": [0.05, 0.08, 0.10, 0.12],
    "revenue": [50, 150, 250, 400],
    "mrr": [50, 150, 250, 400],
    "grade": [3, 6, 9, 10],
    "credits": [1, 2, 3],
    "score": [60, 70, 80, 90],
    "population": [500000, 2000000, 5000000],
    "seats": [80, 150, 200, 250],
    "price_paid": [150, 300, 500, 750],
}


def _sql_quote(v: object) -> str:
    return "'" + str(v).replace("'", "''") + "'"


def _op_phrase(op: str) -> str:
    return {
        ">": "greater than",
        "<": "less than",
        ">=": "at least",
        "<=": "at most",
        "=": "equal to",
    }[op]


def create_db(path: str, ddl: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(ddl)
    conn.commit()
    return conn


def populate(conn: sqlite3.Connection, domain: str, rng: random.Random) -> None:
    if domain == "ecommerce":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO customers VALUES (?,?,?,?,?)",
                (i, f"cust{i}", f"c{i}@x.com", rng.choice(CITIES), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"),
            )
        for i in range(1, 21):
            conn.execute(
                "INSERT INTO products VALUES (?,?,?,?,?)",
                (i, f"prod{i}", rng.choice(CATEGORIES), round(rng.uniform(5, 500), 2), rng.randint(0, 100)),
            )
        for i in range(1, 61):
            conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 40), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", rng.choice(STATUSES), round(rng.uniform(10, 1000), 2)),
            )
        for i in range(1, 121):
            conn.execute(
                "INSERT INTO order_items VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 60), rng.randint(1, 20), rng.randint(1, 5), round(rng.uniform(5, 500), 2)),
            )
    elif domain == "healthcare":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO patients VALUES (?,?,?,?,?)",
                (i, f"pat{i}", f"19{rng.randint(60,99)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", rng.choice(["M", "F"]), rng.choice(CITIES)),
            )
        for i in range(1, 11):
            conn.execute(
                "INSERT INTO doctors VALUES (?,?,?,?)",
                (i, f"doc{i}", rng.choice(SPECIALTIES), rng.choice(DEPARTMENTS)),
            )
        for i in range(1, 81):
            conn.execute(
                "INSERT INTO visits VALUES (?,?,?,?,?,?)",
                (i, rng.randint(1, 40), rng.randint(1, 10), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", rng.choice(DIAGNOSES), round(rng.uniform(50, 1000), 2)),
            )
        for i in range(1, 101):
            conn.execute(
                "INSERT INTO medications VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 80), rng.choice(DRUGS), rng.choice(["10mg", "20mg", "50mg"]), round(rng.uniform(5, 100), 2)),
            )
    elif domain == "logistics":
        for i in range(1, 9):
            conn.execute(
                "INSERT INTO warehouses VALUES (?,?,?,?)",
                (i, f"wh{i}", rng.choice(CITIES), rng.randint(1000, 10000)),
            )
        for i in range(1, 16):
            conn.execute(
                "INSERT INTO drivers VALUES (?,?,?,?)",
                (i, f"drv{i}", f"LIC{i}", rng.randint(1, 8)),
            )
        for i in range(1, 51):
            conn.execute(
                "INSERT INTO shipments VALUES (?,?,?,?,?,?)",
                (i, rng.randint(1, 8), rng.randint(1, 8), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", rng.choice(STATUSES), round(rng.uniform(10, 5000), 2)),
            )
        for i in range(1, 51):
            conn.execute(
                "INSERT INTO routes VALUES (?,?,?,?,?)",
                (i, i, rng.randint(1, 15), round(rng.uniform(10, 2000), 2), round(rng.uniform(1, 48), 2)),
            )
    elif domain == "fintech":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO accounts VALUES (?,?,?,?,?)",
                (i, f"user{i}", rng.choice(ACCT_TYPES), round(rng.uniform(0, 100000), 2), f"2023-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"),
            )
        for i in range(1, 121):
            conn.execute(
                "INSERT INTO transactions VALUES (?,?,?,?,?,?)",
                (i, rng.randint(1, 40), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", round(rng.uniform(1, 5000), 2), rng.choice(TXN_TYPES), rng.choice(MERCHANTS)),
            )
        for i in range(1, 21):
            conn.execute(
                "INSERT INTO loans VALUES (?,?,?,?,?,?)",
                (i, rng.randint(1, 40), round(rng.uniform(1000, 50000), 2), round(rng.uniform(0.03, 0.15), 4), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", rng.choice(LOAN_STATUS)),
            )
    elif domain == "saas":
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO users VALUES (?,?,?,?,?)",
                (i, f"user{i}", f"u{i}@x.com", rng.choice(PLANS), f"2023-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"),
            )
        for i in range(1, 151):
            conn.execute(
                "INSERT INTO events VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 40), rng.choice(EVENT_TYPES), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", round(rng.uniform(0, 500), 2)),
            )
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO subscriptions VALUES (?,?,?,?,?,?)",
                (i, i, rng.choice(PLANS), f"2024-{rng.randint(1,6):02d}-{rng.randint(1,28):02d}", f"2024-{rng.randint(7,12):02d}-{rng.randint(1,28):02d}", round(rng.uniform(10, 500), 2)),
            )
    elif domain == "retail":
        for i in range(1, 9):
            conn.execute(
                "INSERT INTO stores VALUES (?,?,?,?)",
                (i, f"store{i}", rng.choice(CITIES), rng.choice(REGIONS)),
            )
        for i in range(1, 21):
            conn.execute(
                "INSERT INTO items VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 8), f"SKU{i}", round(rng.uniform(1, 100), 2), rng.randint(0, 200)),
            )
        for i in range(1, 61):
            conn.execute(
                "INSERT INTO sales VALUES (?,?,?,?,?,?)",
                (i, rng.randint(1, 8), rng.randint(1, 20), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", rng.randint(1, 10), round(rng.uniform(5, 500), 2)),
            )
    elif domain == "education":
        for i in range(1, 7):
            conn.execute(
                "INSERT INTO schools VALUES (?,?,?,?)",
                (i, f"school{i}", rng.choice(CITIES), rng.choice(SCHOOL_TYPES)),
            )
        for i in range(1, 41):
            conn.execute(
                "INSERT INTO students VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 6), f"stu{i}", rng.randint(1, 12), f"2023-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"),
            )
        for i in range(1, 16):
            conn.execute(
                "INSERT INTO courses VALUES (?,?,?,?)",
                (i, rng.randint(1, 6), f"course{i}", rng.randint(1, 4)),
            )
        for i in range(1, 81):
            conn.execute(
                "INSERT INTO enrollments VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 40), rng.randint(1, 15), round(rng.uniform(50, 100), 2), rng.choice(TERMS)),
            )
    elif domain == "travel":
        for i in range(1, 9):
            conn.execute(
                "INSERT INTO cities VALUES (?,?,?,?)",
                (i, f"city{i}", rng.choice(COUNTRIES), rng.randint(100000, 10000000)),
            )
        for i in range(1, 31):
            conn.execute(
                "INSERT INTO flights VALUES (?,?,?,?,?,?)",
                (i, rng.randint(1, 8), rng.randint(1, 8), f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", round(rng.uniform(50, 1000), 2), rng.randint(50, 300)),
            )
        for i in range(1, 61):
            conn.execute(
                "INSERT INTO bookings VALUES (?,?,?,?,?)",
                (i, rng.randint(1, 30), f"pass{i}", f"2024-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}", round(rng.uniform(50, 1000), 2)),
            )
    conn.commit()


def sample_rows_text(conn: sqlite3.Connection, max_rows: int = 3) -> str:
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


def ddl_for(domain: str) -> str:
    return DDL[domain].strip()


def _distinct_vals(conn: sqlite3.Connection, table: str, col: str, limit: int = 20) -> list[str]:
    try:
        return [
            str(r[0])
            for r in conn.execute(f"SELECT DISTINCT {col} FROM {table} LIMIT {limit}").fetchall()
            if r[0] is not None
        ]
    except Exception:
        return []


def _pick_threshold(col: str, rng: random.Random) -> float | int:
    choices = NUMERIC_RANGE_THRESHOLDS.get(col, [10, 50, 100, 250])
    return rng.choice(choices)


def one_query(domain: str, conn: sqlite3.Connection, rng: random.Random) -> tuple[str, str, str] | None:
    """Return (question, sql, difficulty) with every SQL parameter explicitly stated."""
    m = META[domain]
    tables = m["tables"]
    builders = [
        "count",
        "count_where_text",
        "distinct",
        "agg",
        "agg_where_text",
        "topk",
        "filter_text",
        "filter_num",
        "in_list",
        "between_num",
        "date_after",
        "between_date",
        "multi_where",
        "order_multi",
        "groupby_agg",
        "multi_group",
        "having_count",
        "having_avg",
        "join_select",
        "join_group_sum",
        "join_group_count",
        "join_filter_agg",
        "subquery_avg",
        "window_rank",
        "cte_group_order",
        "left_join_null",
        "exists_q",
        "case_bucket",
        "case_agg",
        "date_strftime",
        "three_join",
    ]
    b = rng.choice(builders)

    if b == "count":
        t = rng.choice(tables)
        q = rng.choice([
            f"How many rows are in the {t} table?",
            f"Count the total number of records in {t}.",
            f"Return the total row count of {t}.",
        ])
        return (q, f"SELECT COUNT(*) FROM {t}", "easy")

    if b == "count_where_text":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        vals = _distinct_vals(conn, t, c)
        if not vals:
            return None
        v = rng.choice(vals)
        q = rng.choice([
            f"How many {t} have {c} equal to '{v}'?",
            f"Count the number of rows in {t} where {c} is '{v}'.",
        ])
        return (q, f"SELECT COUNT(*) FROM {t} WHERE {c} = {_sql_quote(v)}", "easy")

    if b == "distinct":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if not cols:
            return None
        c = rng.choice(cols)
        q = rng.choice([
            f"List the distinct values of {c} from {t}.",
            f"What are the unique {c} values in {t}?",
        ])
        return (q, f"SELECT DISTINCT {c} FROM {t}", "easy")

    if b == "agg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        c = rng.choice(nums)
        agg, word = rng.choice([
            ("AVG", "average"),
            ("SUM", "sum"),
            ("MIN", "minimum"),
            ("MAX", "maximum"),
        ])
        q = rng.choice([
            f"What is the {word} {c} in {t}?",
            f"Compute the {word} value of {c} from the {t} table.",
        ])
        return (q, f"SELECT {agg}({c}) FROM {t}", "easy")

    if b == "agg_where_text":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        c = rng.choice(txts)
        n = rng.choice(nums)
        vals = _distinct_vals(conn, t, c)
        if not vals:
            return None
        v = rng.choice(vals)
        agg, word = rng.choice([("AVG", "average"), ("SUM", "total"), ("MAX", "maximum")])
        return (
            f"What is the {word} {n} for {t} where {c} is '{v}'?",
            f"SELECT {agg}({n}) FROM {t} WHERE {c} = {_sql_quote(v)}",
            "easy",
        )

    if b == "topk":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not cols or not nums:
            return None
        sortc = rng.choice(nums)
        k = rng.choice([3, 5, 10])
        direction, dir_word = rng.choice([("DESC", "highest"), ("ASC", "lowest")])
        sel_cols = rng.sample(cols, min(2, len(cols)))
        sel_sql = ", ".join(sel_cols)
        sel_txt = " and ".join(sel_cols)
        return (
            f"Show {sel_txt} for the {k} {t} with the {dir_word} {sortc}.",
            f"SELECT {sel_sql} FROM {t} ORDER BY {sortc} {direction} LIMIT {k}",
            "easy",
        )

    if b == "filter_text":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        vals = _distinct_vals(conn, t, c)
        if not vals:
            return None
        v = rng.choice(vals)
        return (
            f"Return all columns for {t} where {c} equals '{v}'.",
            f"SELECT * FROM {t} WHERE {c} = {_sql_quote(v)}",
            "easy",
        )

    if b == "filter_num":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        c = rng.choice(nums)
        op = rng.choice([">", "<", ">=", "<="])
        thr = _pick_threshold(c, rng)
        return (
            f"Return all columns from {t} where {c} is {_op_phrase(op)} {thr}.",
            f"SELECT * FROM {t} WHERE {c} {op} {thr}",
            "easy",
        )

    if b == "in_list":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        c = rng.choice(txts)
        vals = _distinct_vals(conn, t, c, limit=12)
        if len(vals) < 2:
            return None
        pick = rng.sample(vals, min(3, len(vals)))
        vsql = ", ".join(_sql_quote(v) for v in pick)
        vtxt = ", ".join(f"'{v}'" for v in pick)
        return (
            f"Show all columns from {t} where {c} is one of {vtxt}.",
            f"SELECT * FROM {t} WHERE {c} IN ({vsql})",
            "easy",
        )

    if b == "between_num":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        c = rng.choice(nums)
        pool = sorted(set(NUMERIC_RANGE_THRESHOLDS.get(c, [10, 50, 100, 250])))
        if len(pool) < 2:
            return None
        lo, hi = sorted(rng.sample(pool, 2))
        return (
            f"Show all columns from {t} where {c} is between {lo} and {hi} inclusive.",
            f"SELECT * FROM {t} WHERE {c} BETWEEN {lo} AND {hi}",
            "easy",
        )

    if b == "date_after":
        date_items = [(t, c) for t, cs in m["dates"].items() for c in cs]
        if not date_items:
            return None
        t, c = rng.choice(date_items)
        cutoff = rng.choice(["2024-03-01", "2024-06-01", "2024-09-01"])
        return (
            f"Show all rows in {t} where {c} is after '{cutoff}'.",
            f"SELECT * FROM {t} WHERE {c} > '{cutoff}'",
            "easy",
        )

    if b == "between_date":
        date_items = [(t, c) for t, cs in m["dates"].items() for c in cs]
        if not date_items:
            return None
        t, c = rng.choice(date_items)
        start, end = rng.choice([
            ("2024-01-01", "2024-06-30"),
            ("2024-07-01", "2024-12-31"),
            ("2024-03-01", "2024-09-30"),
        ])
        return (
            f"Find all columns in {t} where {c} is between '{start}' and '{end}' inclusive.",
            f"SELECT * FROM {t} WHERE {c} BETWEEN '{start}' AND '{end}'",
            "easy",
        )

    if b == "multi_where":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        c1 = rng.choice(txts)
        c2 = rng.choice(nums)
        vals = _distinct_vals(conn, t, c1, limit=12)
        if not vals:
            return None
        v = rng.choice(vals)
        thr = _pick_threshold(c2, rng)
        return (
            f"Select all columns from {t} where {c1} is '{v}' and {c2} is greater than {thr}.",
            f"SELECT * FROM {t} WHERE {c1} = {_sql_quote(v)} AND {c2} > {thr}",
            "easy",
        )

    if b == "order_multi":
        t = rng.choice(tables)
        cols = m["text"].get(t, []) + m["numeric"].get(t, [])
        if len(cols) < 2:
            return None
        c1, c2 = rng.sample(cols, 2)
        k = rng.choice([5, 10])
        return (
            f"Show the first {k} rows from {t} ordered by {c1} ascending, then {c2} descending.",
            f"SELECT * FROM {t} ORDER BY {c1} ASC, {c2} DESC LIMIT {k}",
            "easy",
        )

    if b == "groupby_agg":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        agg_sql, agg_txt = rng.choice([
            ("COUNT(*)", "row count"),
            (f"SUM({n})", f"total {n}"),
            (f"AVG({n})", f"average {n}"),
            (f"MIN({n})", f"minimum {n}"),
            (f"MAX({n})", f"maximum {n}"),
        ])
        return (
            f"For each {g} in {t}, return {g} and the {agg_txt}.",
            f"SELECT {g}, {agg_sql} FROM {t} GROUP BY {g}",
            "hard",
        )

    if b == "multi_group":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if len(txts) < 2 or not nums:
            return None
        g1, g2 = rng.sample(txts, 2)
        n = rng.choice(nums)
        return (
            f"Return {g1}, {g2}, and total {n} from {t}, grouped by {g1} and {g2}.",
            f"SELECT {g1}, {g2}, SUM({n}) FROM {t} GROUP BY {g1}, {g2}",
            "hard",
        )

    if b == "having_count":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        if not txts:
            return None
        g = rng.choice(txts)
        thr = rng.choice([2, 3, 5])
        return (
            f"Show each {g} in {t} and its row count, only for groups with more than {thr} rows.",
            f"SELECT {g}, COUNT(*) FROM {t} GROUP BY {g} HAVING COUNT(*) > {thr}",
            "hard",
        )

    if b == "having_avg":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        thr = _pick_threshold(n, rng)
        return (
            f"List each {g} in {t} and its average {n} where the average {n} is greater than {thr}.",
            f"SELECT {g}, AVG({n}) FROM {t} GROUP BY {g} HAVING AVG({n}) > {thr}",
            "hard",
        )

    if b == "join_select":
        t1, a1, t2, a2, cond = rng.choice(m["joins"])
        c1_pool = m["text"].get(t1, []) + m["numeric"].get(t1, [])
        c2_pool = m["text"].get(t2, []) + m["numeric"].get(t2, [])
        if not c1_pool or not c2_pool:
            return None
        c1 = rng.choice(c1_pool)
        c2 = rng.choice(c2_pool)
        return (
            f"Join {t1} and {t2} on {cond.replace(a1+'.', t1+'.').replace(a2+'.', t2+'.')} and return {t1}.{c1} and {t2}.{c2}.",
            f"SELECT {a1}.{c1}, {a2}.{c2} FROM {t1} {a1} JOIN {t2} {a2} ON {cond}",
            "hard",
        )

    if b == "join_group_sum":
        t1, a1, t2, a2, cond = rng.choice(m["joins"])
        txts = m["text"].get(t1, [])
        nums = m["numeric"].get(t2, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        return (
            f"Show each {t1}.{g} along with the total {t2}.{n} by joining {t1} and {t2}.",
            f"SELECT {a1}.{g}, SUM({a2}.{n}) FROM {t1} {a1} JOIN {t2} {a2} ON {cond} GROUP BY {a1}.{g}",
            "hard",
        )

    if b == "join_group_count":
        t1, a1, t2, a2, cond = rng.choice(m["joins"])
        txts = m["text"].get(t1, [])
        if not txts:
            return None
        g = rng.choice(txts)
        return (
            f"Count the matching {t2} rows for each {t1}.{g} by joining {t1} and {t2}.",
            f"SELECT {a1}.{g}, COUNT(*) FROM {t1} {a1} JOIN {t2} {a2} ON {cond} GROUP BY {a1}.{g}",
            "hard",
        )

    if b == "join_filter_agg":
        t1, a1, t2, a2, cond = rng.choice(m["joins"])
        txts = m["text"].get(t1, [])
        nums = m["numeric"].get(t2, [])
        if not txts or not nums:
            return None
        c1 = rng.choice(txts)
        n = rng.choice(nums)
        vals = _distinct_vals(conn, t1, c1, limit=12)
        if not vals:
            return None
        v = rng.choice(vals)
        return (
            f"What is the total {t2}.{n} for {t1} records where {t1}.{c1} is '{v}'?",
            f"SELECT SUM({a2}.{n}) FROM {t1} {a1} JOIN {t2} {a2} ON {cond} WHERE {a1}.{c1} = {_sql_quote(v)}",
            "hard",
        )

    if b == "subquery_avg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        return (
            f"Return all columns from {t} where {n} is above the average {n} in {t}.",
            f"SELECT * FROM {t} WHERE {n} > (SELECT AVG({n}) FROM {t})",
            "hard",
        )

    if b == "window_rank":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        return (
            f"Select all columns from {t} plus a RANK() column named rnk ordered by {n} descending.",
            f"SELECT *, RANK() OVER (ORDER BY {n} DESC) AS rnk FROM {t}",
            "hard",
        )

    if b == "cte_group_order":
        t = rng.choice(tables)
        txts = m["text"].get(t, [])
        nums = m["numeric"].get(t, [])
        if not txts or not nums:
            return None
        g = rng.choice(txts)
        n = rng.choice(nums)
        return (
            f"Compute the total {n} (aliased as total) per {g} in {t}, and return {g} and total ordered by total descending.",
            f"WITH s AS (SELECT {g}, SUM({n}) AS total FROM {t} GROUP BY {g}) SELECT {g}, total FROM s ORDER BY total DESC",
            "hard",
        )

    if b == "left_join_null":
        t1, a1, t2, a2, cond, null_col, sel_col, desc = rng.choice(m["anti_joins"])
        return (
            f"List the {sel_col} of {desc}.",
            f"SELECT {a1}.{sel_col} FROM {t1} {a1} LEFT JOIN {t2} {a2} ON {cond} WHERE {null_col} IS NULL",
            "hard",
        )

    if b == "exists_q":
        t1, a1, t2, a2, cond, sel_col, desc = rng.choice(m["exists_joins"])
        return (
            f"List the {sel_col} of {desc}.",
            f"SELECT {a1}.{sel_col} FROM {t1} {a1} WHERE EXISTS (SELECT 1 FROM {t2} {a2} WHERE {cond})",
            "hard",
        )

    if b == "case_bucket":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        thr = _pick_threshold(n, rng)
        return (
            f"From {t}, return {n} and a column named bucket equal to 'high' if {n} > {thr} else 'low'.",
            f"SELECT {n}, CASE WHEN {n} > {thr} THEN 'high' ELSE 'low' END AS bucket FROM {t}",
            "hard",
        )

    if b == "case_agg":
        t = rng.choice(tables)
        nums = m["numeric"].get(t, [])
        if not nums:
            return None
        n = rng.choice(nums)
        thr = _pick_threshold(n, rng)
        return (
            f"Count how many rows in {t} have {n} greater than {thr}, returning the result as high_count.",
            f"SELECT SUM(CASE WHEN {n} > {thr} THEN 1 ELSE 0 END) AS high_count FROM {t}",
            "hard",
        )

    if b == "date_strftime":
        date_items = [(t, c) for t, cs in m["dates"].items() for c in cs]
        if not date_items:
            return None
        t, c = rng.choice(date_items)
        return (
            f"For each month (strftime '%m' of {c} as m) in {t}, return m and the row count.",
            f"SELECT strftime('%m', {c}) AS m, COUNT(*) FROM {t} GROUP BY m",
            "hard",
        )

    if b == "three_join":
        if domain == "ecommerce":
            return (
                "Return customer name, product name, and order item quantity for every order item by joining customers, orders, order_items, and products.",
                "SELECT c.name, p.name, oi.quantity FROM customers c JOIN orders o ON c.id = o.customer_id JOIN order_items oi ON o.id = oi.order_id JOIN products p ON p.id = oi.product_id",
                "hard",
            )
        if domain == "healthcare":
            return (
                "Return patient name, doctor name, and medication drug for every prescribed medication by joining patients, visits, doctors, and medications.",
                "SELECT p.name, d.name, m.drug FROM patients p JOIN visits v ON p.id = v.patient_id JOIN doctors d ON d.id = v.doctor_id JOIN medications m ON v.id = m.visit_id",
                "hard",
            )
        if domain == "education":
            return (
                "Return student name, course title, and score for every enrollment by joining students, enrollments, and courses.",
                "SELECT st.name, c.title, e.score FROM students st JOIN enrollments e ON st.id = e.student_id JOIN courses c ON c.id = e.course_id",
                "hard",
            )
        if domain == "retail":
            return (
                "Return store name, item sku, and sale revenue for every sale by joining stores, sales, and items.",
                "SELECT s.name, i.sku, sa.revenue FROM stores s JOIN sales sa ON s.id = sa.store_id JOIN items i ON i.id = sa.item_id",
                "hard",
            )
        return None

    return None


def gen_db_examples(domain: str, db_path: str, n_target: int, rng: random.Random) -> list[tuple[str, str, str]]:
    from src.verifiers.sql_checker import is_read_only, schema_valid, syntax_valid

    ddl = ddl_for(domain)
    conn = sqlite3.connect(db_path)
    valid: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    attempts = 0
    while len(valid) < n_target and attempts < n_target * 40:
        attempts += 1
        r = one_query(domain, conn, rng)
        if r is None:
            continue
        q, sql, diff = r
        if not is_read_only(sql) or not syntax_valid(sql) or not schema_valid(sql, ddl):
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
        valid.append((q, sql, diff))
    conn.close()
    return valid


def make_split_dbs(
    out_dir: str, num: int, offset: int, rng: random.Random, domains: list[str] | None = None
) -> list[tuple[str, str, str]]:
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


def main() -> None:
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
            for q, sql, diff in exs:
                recs.append(
                    {
                        "id": str(uuid.uuid4()),
                        "db_id": db_id,
                        "domain": domain,
                        "difficulty": diff,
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

    # Filter any exact question/SQL overlap across splits.
    train_qs = {r["question"].strip().lower() for r in train_recs}
    train_sqls = {r["sql"].strip().lower() for r in train_recs}
    test_recs = [
        r
        for r in test_recs
        if r["question"].strip().lower() not in train_qs
        and r["sql"].strip().lower() not in train_sqls
    ]

    from src.data.filter_dedup import dedup_exact, dedup_minhash

    def dedup(recs):
        # Deduplicate strictly by normalized question+SQL (high threshold so valid varied queries stay).
        recs = dedup_exact(recs)
        recs = dedup_minhash(recs, threshold=cfg["dedup_jaccard"])
        return recs

    test_recs = dedup(test_recs)
    val_recs = dedup(val_recs)
    train_recs = dedup(train_recs)

    rng.shuffle(train_recs)
    # Give SFT a balanced mix of easy AND hard examples so it learns joins/group-by/CTE/windows;
    # give GRPO hard multi-clause / multi-table examples from diverse DBs for verifier-driven RL.
    hard_train = [r for r in train_recs if r["difficulty"] == "hard"]
    easy_train = [r for r in train_recs if r["difficulty"] == "easy"]

    grpo_count = min(len(hard_train) // 2, cfg.get("grpo_examples", 400))
    grpo_recs = hard_train[:grpo_count]
    sft_recs = easy_train + hard_train[grpo_count:]
    rng.shuffle(sft_recs)

    max_train = cfg["max_train_examples"]
    if len(sft_recs) + len(grpo_recs) > max_train:
        sft_recs = sft_recs[: max(0, max_train - len(grpo_recs))]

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
            "sft_hard": sum(1 for r in sft_recs if r["difficulty"] == "hard"),
            "grpo": len(grpo_recs),
            "val": len(val_recs),
            "test": len(test_recs),
            "test_hard": sum(1 for r in test_recs if r["difficulty"] == "hard"),
        },
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
