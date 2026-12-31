# SQL SLM Post-Training — Per-Case Evaluation Report

All metrics below are generated reproducibly with zero external API keys against real read-only SQLite databases.

## Suite: `spider_test` (n=956)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **56.49** | [53.2, 59.7] | 98.22 | 98.22 | 98.22 | 94.25 | 353 | 840 |
| `sft_clean` | **61.61** | [58.3, 64.8] | 99.90 | 99.90 | 99.90 | 94.56 | 305 | 728 |
| `sft_clean_grpo` | **62.13** | [58.9, 65.4] | 100.00 | 100.00 | 100.00 | 94.46 | 297 | 725 |

### Execution Accuracy by Difficulty

| Variant | easy EX (%) | hard EX (%) | medium EX (%) |
| --- | ---: | ---: | ---: |
| `base` | 79.7 (n=305) | 32.6 (n=258) | 54.2 (n=393) |
| `sft_clean` | 83.3 (n=305) | 43.0 (n=258) | 57.0 (n=393) |
| `sft_clean_grpo` | 83.3 (n=305) | 43.8 (n=258) | 57.8 (n=393) |

### Failure Category Counts (Last Variant)

| Failure Category | Count |
| --- | ---: |
| JOIN / multi-table logic error | 126 |
| Hallucinated column or table | 113 |
| Missed JOIN | 43 |
| GROUP BY / HAVING / aggregation error | 23 |
| Subquery / set-op logic error | 17 |
| WHERE filter / literal mismatch | 15 |
| Projection / semantic mismatch | 11 |
| Syntax or ambiguity error | 8 |
| ORDER BY / LIMIT / column mismatch | 6 |

### Spot-Check Wins: `base` fails → `sft_clean_grpo` succeeds (136 cases)

- **`concert_singer` (easy)** — What are all distinct countries where singers above age 20 are from?
  - `base`: `SELECT Country FROM singer WHERE Age > 20;`
  - `sft_clean_grpo`: `SELECT DISTINCT Country FROM singer WHERE Age > 20`
  - Gold: `SELECT DISTINCT country FROM singer WHERE age > 20`
- **`concert_singer` (medium)** — List all song names by singers above the average age.
  - `base`: `SELECT s.Song_Name
FROM singer s
JOIN singer_in_concert sic ON s.Singer_ID = sic.Singer_ID
JOIN concert c ON sic.concert_ID = c.concert_ID
WHERE s.Age > (SELECT AVG(Age) FROM singer)`
  - `sft_clean_grpo`: `SELECT song_name FROM singer WHERE age > (SELECT avg(age) FROM singer)`
  - Gold: `SELECT song_name FROM singer WHERE age > (SELECT avg(age) FROM singer)`
- **`concert_singer` (medium)** — What are all the song names by singers who are older than average?
  - `base`: `SELECT s.Song_Name
FROM singer s
JOIN singer_in_concert sic ON s.Singer_ID = sic.Singer_ID
JOIN concert c ON sic.concert_ID = c.concert_ID
WHERE s.Age > (SELECT AVG(Age) FROM singer)`
  - `sft_clean_grpo`: `SELECT song_name FROM singer WHERE age > (SELECT avg(age) FROM singer)`
  - Gold: `SELECT song_name FROM singer WHERE age > (SELECT avg(age) FROM singer)`
- **`concert_singer` (medium)** — Show the stadium name and the number of concerts in each stadium.
  - `base`: `SELECT s.Name, COUNT(*) AS NumConcerts
FROM stadium s
JOIN singer_in_concert sic ON s.Stadium_ID = sic.Stadium_ID
JOIN concert c ON sic.concert_ID = c.concert_ID
GROUP BY s.Stadium_ID;`
  - `sft_clean_grpo`: `SELECT stadium.name , COUNT(*) FROM concert JOIN stadium ON concert.stadium_id = stadium.stadium_id GROUP BY stadium.name`
  - Gold: `SELECT T2.name , count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id GROUP BY T1.stadium_id`
- **`concert_singer` (hard)** — Show countries where a singer above age 40 and a singer below 30 are from.
  - `base`: `SELECT s.Country 
FROM singer s 
WHERE s.Age > 40 
UNION 
SELECT s.Country 
FROM singer s 
WHERE s.Age < 30;`
  - `sft_clean_grpo`: `SELECT Country FROM singer WHERE Age > 40 INTERSECT SELECT Country FROM singer WHERE Age < 30`
  - Gold: `SELECT country FROM singer WHERE age > 40 INTERSECT SELECT country FROM singer WHERE age < 30`
- **`concert_singer` (hard)** — What are the names of all stadiums that did not have a concert in 2014?
  - `base`: `SELECT s.Name 
FROM stadium s 
WHERE NOT EXISTS (
    SELECT 1 
    FROM singer_in_concert sic 
    JOIN concert c ON sic.concert_ID = c.concert_ID 
    WHERE c.Year = '2014' AND sic.Singer_ID = s.Singer_ID
);`
  - `sft_clean_grpo`: `SELECT stadium.Name FROM stadium EXCEPT SELECT stadium.Name FROM stadium JOIN concert ON stadium.Stadium_ID = concert.Stadium_ID WHERE concert.Year = "2014"`
  - Gold: `SELECT name FROM stadium EXCEPT SELECT T2.name FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year = 2014`
- **`pets_1` (medium)** — How many dog pets are raised by female students?
  - `base`: `SELECT COUNT(*) 
FROM Has_Pet 
JOIN Student ON Has_Pet.StuID = Student.StuID 
WHERE Student.Sex = 'F' AND Student.Major = (SELECT Major FROM Student WHERE Student.StuID = Has_Pet.StuID) AND Pets.PetType = 'dog';`
  - `sft_clean_grpo`: `SELECT count(*) FROM Has_Pet JOIN Pets ON Has_Pet.petid = Pets.petid JOIN Student ON Has_Pet.stuid = Student.stuid WHERE Pets.pettype = "dog" AND Student.sex = "F"`
  - Gold: `SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T2.petid = T3.petid WHERE T1.sex = 'F' AND T3.pettype = 'dog'`
- **`pets_1` (hard)** — Find the first name of students who have both cat and dog pets .
  - `base`: `SELECT Student.Fname
FROM Student
JOIN Has_Pet ON Student.StuID = Has_Pet.StuID
WHERE PetType = 'cat'
AND PetID = (SELECT PetID FROM Pets WHERE PetType = 'cat')
AND PetID = (SELECT PetID FROM Pets WHERE PetType = 'dog')
AND Student.StuID IN (
    SELECT StuID FROM Has_Pet
    WHERE PetID IN (SELECT PetID FROM Pets WHERE PetType IN ('cat', 'dog'))
);`
  - `sft_clean_grpo`: `SELECT Student.fname FROM Has_Pet JOIN Pets ON Has_Pet.petid = Pets.petid JOIN Student ON Has_Pet.stuid = Student.stuid WHERE Pets.pettype = "cat" INTERSECT SELECT Student.fname FROM Has_Pet JOIN Pets ON Has_Pet.petid = Pets.petid JOIN Student ON Has_Pet.stuid = Student.stuid WHERE Pets.pettype = "dog"`
  - Gold: `select t1.fname from student as t1 join has_pet as t2 on t1.stuid = t2.stuid join pets as t3 on t3.petid = t2.petid where t3.pettype = 'cat' intersect select t1.fname from student as t1 join has_pet as t2 on t1.stuid = t2.stuid join pets as t3 on t3.petid = t2.petid where t3.pettype = 'dog'`

Full per-case CSV: [`results_spider_test.csv`](results_spider_test.csv)

## Suite: `synthetic_ood` (n=275)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **93.09** | [89.8, 96.0] | 100.00 | 100.00 | 100.00 | 98.91 | 242 | 384 |
| `sft_clean` | **93.45** | [90.5, 96.4] | 100.00 | 100.00 | 100.00 | 98.55 | 193 | 226 |
| `sft_clean_grpo` | **93.82** | [90.9, 96.7] | 100.00 | 100.00 | 100.00 | 98.55 | 193 | 235 |

### Execution Accuracy by Difficulty

| Variant | easy EX (%) | hard EX (%) |
| --- | ---: | ---: |
| `base` | 99.3 (n=151) | 85.5 (n=124) |
| `sft_clean` | 98.7 (n=151) | 87.1 (n=124) |
| `sft_clean_grpo` | 98.7 (n=151) | 87.9 (n=124) |

### Failure Category Counts (Last Variant)

| Failure Category | Count |
| --- | ---: |
| JOIN / multi-table logic error | 5 |
| Hallucinated column or table | 5 |
| ORDER BY / LIMIT / column mismatch | 3 |
| Subquery / set-op logic error | 2 |
| GROUP BY / HAVING / aggregation error | 1 |
| Missed JOIN | 1 |

### Spot-Check Wins: `base` fails → `sft_clean_grpo` succeeds (15 cases)

- **`travel_1001` (hard)** — List the id of flight IDs that have at least one booking.
  - `base`: `SELECT DISTINCT flights.id FROM flights JOIN bookings ON flights.flight_id = bookings.flight_id;`
  - `sft_clean_grpo`: `SELECT id FROM flights WHERE id IN (SELECT flight_id FROM bookings)`
  - Gold: `SELECT f.id FROM flights f WHERE EXISTS (SELECT 1 FROM bookings b WHERE b.flight_id = f.id)`
- **`education_1003` (hard)** — List each term in enrollments and its average score where the average score is greater than 60.
  - `base`: `SELECT term, AVG(score) AS average_score
FROM enrollments
WHERE score > 60
GROUP BY term`
  - `sft_clean_grpo`: `SELECT term , avg(score) FROM enrollments GROUP BY term HAVING avg(score) > 60`
  - Gold: `SELECT term, AVG(score) FROM enrollments GROUP BY term HAVING AVG(score) > 60`
- **`travel_1004` (hard)** — List the name of cities with no departing flights.
  - `base`: `SELECT cities.name
FROM cities
WHERE cities.id NOT IN (
    SELECT DISTINCT origin_city
    FROM flights
    UNION
    SELECT DISTINCT dest_city
    FROM flights
)`
  - `sft_clean_grpo`: `SELECT name FROM cities WHERE id NOT IN (SELECT origin_city FROM flights)`
  - Gold: `SELECT c.name FROM cities c LEFT JOIN flights f ON c.id = f.origin_city WHERE f.id IS NULL`
- **`travel_1004` (hard)** — List the name of cities that have at least one departing flight.
  - `base`: `SELECT name FROM cities WHERE id IN (SELECT origin_city FROM flights UNION SELECT dest_city FROM flights);`
  - `sft_clean_grpo`: `SELECT name FROM cities WHERE id IN (SELECT origin_city FROM flights)`
  - Gold: `SELECT c.name FROM cities c WHERE EXISTS (SELECT 1 FROM flights f WHERE f.origin_city = c.id)`
- **`travel_1004` (hard)** — Compute the total price_paid (aliased as total) per passenger in bookings, and return passenger and total ordered by total descending.
  - `base`: `SELECT passenger, total FROM (SELECT passenger, SUM(price_paid) AS total FROM bookings GROUP BY passenger) AS sub;`
  - `sft_clean_grpo`: `SELECT passenger , sum(price_paid) AS total FROM bookings GROUP BY passenger ORDER BY total DESC`
  - Gold: `WITH s AS (SELECT passenger, SUM(price_paid) AS total FROM bookings GROUP BY passenger) SELECT passenger, total FROM s ORDER BY total DESC`
- **`retail_1005` (hard)** — Compute the total price (aliased as total) per sku in items, and return sku and total ordered by total descending.
  - `base`: `SELECT i.sku, SUM(i.price * i.stock) AS total
FROM items i
GROUP BY i.sku
ORDER BY total DESC;`
  - `sft_clean_grpo`: `SELECT sku, SUM(price) AS total FROM items GROUP BY sku ORDER BY total DESC`
  - Gold: `WITH s AS (SELECT sku, SUM(price) AS total FROM items GROUP BY sku) SELECT sku, total FROM s ORDER BY total DESC`
- **`retail_1008` (hard)** — Show each stores.name along with the total sales.revenue by joining stores and sales.
  - `base`: `SELECT s.name, SUM(s.revenue) AS total_revenue
FROM stores s
JOIN sales s2 ON s.id = s2.store_id
GROUP BY s.id, s.name`
  - `sft_clean_grpo`: `SELECT stores.name, SUM(sales.revenue) FROM sales JOIN stores ON sales.store_id = stores.id GROUP BY sales.store_id`
  - Gold: `SELECT s.name, SUM(sa.revenue) FROM stores s JOIN sales sa ON s.id = sa.store_id GROUP BY s.name`
- **`retail_1008` (hard)** — Return store name, item sku, and sale revenue for every sale by joining stores, sales, and items.
  - `base`: `SELECT s.name AS store_name, i.sku AS item_sku, sre.revenue AS sale_revenue
FROM stores s
JOIN items i ON s.id = i.store_id
JOIN sales sre ON i.id = sre.item_id
WHERE sre.store_id = s.id;`
  - `sft_clean_grpo`: `SELECT stores.name, items.sku, sales.revenue FROM sales JOIN items ON sales.item_id = items.id JOIN stores ON sales.store_id = stores.id`
  - Gold: `SELECT s.name, i.sku, sa.revenue FROM stores s JOIN sales sa ON s.id = sa.store_id JOIN items i ON i.id = sa.item_id`

Full per-case CSV: [`results_synthetic_ood.csv`](results_synthetic_ood.csv)
