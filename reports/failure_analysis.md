# Failure Mode Analysis

## Suite: `spider_test` (n=100)

### Error Buckets Across Variants

| Failure Category | `base` | `sft` | `sft_grpo` | `grpo_direct` |
| --- | ---: | ---: | ---: | ---: |
| GROUP BY / HAVING / aggregation error | 6 | 4 | 4 | 5 |
| Hallucinated column or table | 10 | 30 | 27 | 8 |
| JOIN / multi-table logic error | 12 | 5 | 6 | 12 |
| Missed JOIN | 4 | 7 | 7 | 8 |
| ORDER BY / LIMIT / column mismatch | 2 | 1 | 1 | 2 |
| Subquery / set-op logic error | 2 | 2 | 2 | 2 |
| Syntax or ambiguity error | 1 | 0 | 0 | 1 |
| WHERE filter / literal mismatch | 2 | 1 | 1 | 2 |

**Delta (`base` → `grpo_direct`):** +2 fixed, -3 regressed (net -1 queries).

**Delta (`sft` → `sft_grpo`):** +2 fixed, -0 regressed (net +2 queries).

### GRPO Wins (`sft` fails → `sft_grpo` succeeds)

1. **`world_1` (medium)** — What are the regions that use English or Dutch?
   - `sft`: `SELECT DISTINCT Region FROM countrylanguage WHERE Language IN ('English', 'Dutch')`
   - `sft_grpo`: `SELECT DISTINCT Region FROM countrylanguage JOIN country ON countrylanguage.CountryCode = country.Code WHERE Language IN ('English', 'Dutch')`
   - Gold: `SELECT DISTINCT T1.Region FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = "English" OR T2.Language = "Dutch"`
2. **`orchestra` (medium)** — What are the names of conductors as well as the corresonding orchestras that they have conducted?
   - `sft`: `SELECT T1.name , T2.name FROM conductor AS T1 JOIN orchestra AS T2 ON T1.conductor_id = T2.conductor_id`
   - `sft_grpo`: `SELECT T1.name , T2.orchestra FROM conductor AS T1 JOIN orchestra AS T2 ON T1.conductor_id = T2.conductor_id`
   - Gold: `SELECT T1.Name , T2.Orchestra FROM conductor AS T1 JOIN orchestra AS T2 ON T1.Conductor_ID = T2.Conductor_ID`

### Sample Remaining Failures (`grpo_direct`, showing up to 8 of 40)

1. **`flight_2` (hard, Missed JOIN)** — What is the abbreviation of the airilne has the fewest flights and what country is it in?
   - Predicted: `SELECT a.Abbreviation, a.Country
FROM airlines a
WHERE a.Airline IN (
    SELECT f.Airline
    FROM flights f
    GROUP BY f.Airline
    ORDER BY COUNT(f.FlightNo) ASC
    LIMIT 1
)`
   - Gold: `SELECT T1.Abbreviation , T1.Country FROM AIRLINES AS T1 JOIN FLIGHTS AS T2 ON T1.uid = T2.Airline GROUP BY T1.Airline ORDER BY count(*) LIMIT 1`
2. **`car_1` (medium, Hallucinated column or table)** — What is the accelerate of the car make amc hornet sportabout (sw)?
   - Predicted: `SELECT accelerate FROM cars_data WHERE Make = 'amc' AND Model = 'hornet sportabout (sw)';`
   - Gold: `SELECT T1.Accelerate FROM CARS_DATA AS T1 JOIN CAR_NAMES AS T2 ON T1.Id = T2.MakeId WHERE T2.Make = 'amc hornet sportabout (sw)'`
   - Error: `no such column: Make`
3. **`tvshow` (medium, ORDER BY / LIMIT / column mismatch)** — What are all of the episodes ordered by ratings?
   - Predicted: `SELECT TV_series.Episode, TV_series.Rating
FROM TV_series
ORDER BY TV_series.Rating DESC`
   - Gold: `SELECT Episode FROM TV_series ORDER BY rating`
4. **`world_1` (hard, Missed JOIN)** — What language is predominantly spoken in Aruba?
   - Predicted: `SELECT Language FROM countrylanguage WHERE CountryCode = 'ABW' AND IsOfficial = 'T';`
   - Gold: `SELECT T2.Language FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T1.Name = "Aruba" ORDER BY Percentage DESC LIMIT 1`
5. **`dog_kennels` (medium, JOIN / multi-table logic error)** — List the first name of all the professionals along with the description of the treatment they have done.
   - Predicted: `SELECT Professionals.first_name, Treatment_Types.treatment_type_description
FROM Professionals
JOIN Treatments ON Professionals.professional_id = Treatments.professional_id
JOIN Treatment_Types ON Treatments.treatment_type_code = Treatment_Types.treatment_type_code;`
   - Gold: `SELECT DISTINCT T1.first_name , T3.treatment_type_description FROM professionals AS T1 JOIN Treatments AS T2 ON T1.professional_id = T2.professional_id JOIN Treatment_types AS T3 ON T2.treatment_type_code = T3.treatment_type_code`
6. **`world_1` (hard, Subquery / set-op logic error)** — What are the codes of the countries that do not speak English and whose government forms are not Republic?
   - Predicted: `SELECT c.Code
FROM country c
WHERE c.Code IN (
    SELECT cl.CountryCode
    FROM countrylanguage cl
    WHERE cl.IsOfficial = 'F'
) AND c.GovernmentForm != 'Republic';`
   - Gold: `SELECT Code FROM country WHERE GovernmentForm != "Republic" EXCEPT SELECT CountryCode FROM countrylanguage WHERE LANGUAGE = "English"`
7. **`flight_2` (hard, Missed JOIN)** — Find all airlines that have fewer than 200 flights.
   - Predicted: `SELECT Airline FROM flights GROUP BY Airline HAVING COUNT(*) < 200`
   - Gold: `SELECT T1.Airline FROM AIRLINES AS T1 JOIN FLIGHTS AS T2 ON T1.uid = T2.Airline GROUP BY T1.Airline HAVING count(*) < 200`
8. **`concert_singer` (hard, JOIN / multi-table logic error)** — Show the stadium name and capacity with most number of concerts in year 2014 or after.
   - Predicted: `SELECT s.Name, s.Capacity
FROM stadium s
JOIN concert c ON s.Stadium_ID = c.Stadium_ID
WHERE c.Year >= '2014'
ORDER BY COUNT(c.concert_ID) DESC
LIMIT 1;`
   - Gold: `SELECT T2.name , T2.capacity FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year >= 2014 GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1`
   - Error: `misuse of aggregate: COUNT()`

## Suite: `synthetic_ood` (n=50)

### Error Buckets Across Variants

| Failure Category | `base` | `sft` | `sft_grpo` | `grpo_direct` |
| --- | ---: | ---: | ---: | ---: |
| GROUP BY / HAVING / aggregation error | 1 | 0 | 0 | 1 |
| Hallucinated column or table | 1 | 1 | 1 | 1 |
| JOIN / multi-table logic error | 0 | 2 | 2 | 0 |
| ORDER BY / LIMIT / column mismatch | 1 | 2 | 2 | 1 |
| Subquery / set-op logic error | 1 | 1 | 2 | 1 |
| Syntax or ambiguity error | 0 | 1 | 1 | 0 |

**Delta (`base` → `grpo_direct`):** +0 fixed, -0 regressed (net +0 queries).

**Delta (`sft` → `sft_grpo`):** +0 fixed, -1 regressed (net -1 queries).

### Sample Remaining Failures (`grpo_direct`, showing up to 8 of 4)

1. **`education_1000` (hard, ORDER BY / LIMIT / column mismatch)** — Select all columns from courses plus a RANK() column named rnk ordered by credits descending.
   - Predicted: `SELECT 
    courses.id AS course_id,
    courses.title AS course_title,
    courses.credits AS credits,
    RANK() OVER (ORDER BY courses.credits DESC) AS rnk
FROM 
    courses`
   - Gold: `SELECT *, RANK() OVER (ORDER BY credits DESC) AS rnk FROM courses`
2. **`travel_1001` (hard, Hallucinated column or table)** — List the id of flight IDs that have at least one booking.
   - Predicted: `SELECT DISTINCT flights.id FROM flights JOIN bookings ON flights.flight_id = bookings.flight_id;`
   - Gold: `SELECT f.id FROM flights f WHERE EXISTS (SELECT 1 FROM bookings b WHERE b.flight_id = f.id)`
   - Error: `no such column: flights.flight_id`
3. **`education_1003` (hard, Subquery / set-op logic error)** — Compute the total credits (aliased as total) per title in courses, and return title and total ordered by total descending.
   - Predicted: `SELECT courses.title, SUM(courses.credits) AS total
FROM courses
GROUP BY courses.title
ORDER BY total DESC;`
   - Gold: `WITH s AS (SELECT title, SUM(credits) AS total FROM courses GROUP BY title) SELECT title, total FROM s ORDER BY total DESC`
4. **`education_1003` (hard, GROUP BY / HAVING / aggregation error)** — List each term in enrollments and its average score where the average score is greater than 60.
   - Predicted: `SELECT term, AVG(score) AS average_score
FROM enrollments
WHERE score > 60
GROUP BY term`
   - Gold: `SELECT term, AVG(score) FROM enrollments GROUP BY term HAVING AVG(score) > 60`
