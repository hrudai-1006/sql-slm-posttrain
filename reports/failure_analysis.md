# Failure Mode Analysis

## Suite: `spider_test` (n=956)

### Error Buckets Across Variants

| Failure Category | `base` | `sft_clean` | `sft_clean_grpo` |
| --- | ---: | ---: | ---: |
| Format / missing <sql> tag | 17 | 1 | 0 |
| GROUP BY / HAVING / aggregation error | 51 | 24 | 23 |
| Hallucinated column or table | 77 | 114 | 113 |
| JOIN / multi-table logic error | 132 | 122 | 126 |
| Missed JOIN | 55 | 48 | 43 |
| ORDER BY / LIMIT / column mismatch | 11 | 7 | 6 |
| Projection / semantic mismatch | 17 | 11 | 11 |
| Subquery / set-op logic error | 26 | 17 | 17 |
| Syntax or ambiguity error | 11 | 8 | 8 |
| WHERE filter / literal mismatch | 19 | 15 | 15 |

**Delta (`base` → `sft_clean_grpo`):** +136 fixed, -82 regressed (net +54 queries).

### Sample Remaining Failures (`sft_clean_grpo`, showing up to 8 of 362)

1. **`concert_singer` (medium, JOIN / multi-table logic error)** — Show the name and the release year of the song by the youngest singer.
   - Predicted: `SELECT singer.Song_release_year FROM singer JOIN singer_in_concert ON singer.Singer_ID = singer_in_concert.Singer_ID JOIN concert ON singer_in_concert.concert_ID = concert.concert_ID WHERE singer.Age = (SELECT MIN(Age) FROM singer)`
   - Gold: `SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1`
2. **`concert_singer` (medium, JOIN / multi-table logic error)** — What are the names and release years for all the songs of the youngest singer?
   - Predicted: `SELECT singer.Song_release_year , singer.Name FROM singer JOIN singer_in_concert ON singer.Singer_ID = singer_in_concert.Singer_ID JOIN concert ON singer_in_concert.concert_ID = concert.concert_ID WHERE concert.Year = (SELECT min(year) FROM concert)`
   - Gold: `SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1`
3. **`concert_singer` (easy, Projection / semantic mismatch)** — What is the maximum capacity and the average of all stadiums ?
   - Predicted: `SELECT max(Capacity) , avg(Average) FROM stadium`
   - Gold: `select max(capacity), average from stadium`
4. **`concert_singer` (medium, Hallucinated column or table)** — What is the name and capacity for the stadium with highest average attendance?
   - Predicted: `SELECT stadium.Name , stadium.Capacity FROM stadium JOIN (SELECT Stadium_ID , AVG(Average) FROM stadium GROUP BY Stadium_ID) AS avg_stadium ON stadium.Stadium_ID = avg_stadium.Stadium_ID ORDER BY avg_stadium.Average DESC LIMIT 1`
   - Gold: `SELECT name , capacity FROM stadium ORDER BY average DESC LIMIT 1`
   - Error: `no such column: avg_stadium.Average`
5. **`concert_singer` (medium, Hallucinated column or table)** — What is the name and capacity for the stadium with the highest average attendance?
   - Predicted: `SELECT stadium.Name , stadium.Capacity FROM stadium JOIN (SELECT Stadium_ID , AVG(Average) FROM stadium GROUP BY Stadium_ID) AS avg_stadium ON stadium.Stadium_ID = avg_stadium.Stadium_ID ORDER BY avg_stadium.Average DESC LIMIT 1`
   - Gold: `SELECT name , capacity FROM stadium ORDER BY average DESC LIMIT 1`
   - Error: `no such column: avg_stadium.Average`
6. **`concert_singer` (medium, JOIN / multi-table logic error)** — For each stadium, how many concerts play there?
   - Predicted: `SELECT stadium.Location , COUNT(*) FROM concert JOIN stadium ON concert.Stadium_ID = stadium.Stadium_ID GROUP BY stadium.Location`
   - Gold: `SELECT T2.name , count(*) FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id GROUP BY T1.stadium_id`
7. **`concert_singer` (hard, JOIN / multi-table logic error)** — Show the stadium name and capacity with most number of concerts in year 2014 or after.
   - Predicted: `SELECT stadium.name , stadium.capacity FROM stadium JOIN concert ON stadium.stadium_id = concert.stadium_id WHERE concert.year >= "2014"`
   - Gold: `SELECT T2.name , T2.capacity FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year >= 2014 GROUP BY T2.stadium_id ORDER BY count(*) DESC LIMIT 1`
8. **`concert_singer` (hard, JOIN / multi-table logic error)** — What is the name and capacity of the stadium with the most concerts after 2013 ?
   - Predicted: `SELECT stadium.Name , stadium.Capacity FROM stadium JOIN concert ON stadium.Stadium_ID = concert.Stadium_ID WHERE concert.Year > "2013"`
   - Gold: `select t2.name , t2.capacity from concert as t1 join stadium as t2 on t1.stadium_id = t2.stadium_id where t1.year > 2013 group by t2.stadium_id order by count(*) desc limit 1`

## Suite: `synthetic_ood` (n=275)

### Error Buckets Across Variants

| Failure Category | `base` | `sft_clean` | `sft_clean_grpo` |
| --- | ---: | ---: | ---: |
| GROUP BY / HAVING / aggregation error | 2 | 1 | 1 |
| Hallucinated column or table | 3 | 5 | 5 |
| JOIN / multi-table logic error | 5 | 6 | 5 |
| Missed JOIN | 2 | 1 | 1 |
| ORDER BY / LIMIT / column mismatch | 2 | 3 | 3 |
| Projection / semantic mismatch | 1 | 0 | 0 |
| Subquery / set-op logic error | 4 | 2 | 2 |

**Delta (`base` → `sft_clean_grpo`):** +15 fixed, -13 regressed (net +2 queries).

### Sample Remaining Failures (`sft_clean_grpo`, showing up to 8 of 17)

1. **`education_1000` (hard, ORDER BY / LIMIT / column mismatch)** — Select all columns from courses plus a RANK() column named rnk ordered by credits descending.
   - Predicted: `SELECT id , title , credits , RANK() OVER (ORDER BY credits DESC) FROM courses`
   - Gold: `SELECT *, RANK() OVER (ORDER BY credits DESC) AS rnk FROM courses`
2. **`retail_1002` (hard, GROUP BY / HAVING / aggregation error)** — List each sku in items and its average price where the average price is greater than 400.
   - Predicted: `SELECT sku , avg(price) FROM items WHERE avg(price) > 400 GROUP BY sku`
   - Gold: `SELECT sku, AVG(price) FROM items GROUP BY sku HAVING AVG(price) > 400`
   - Error: `misuse of aggregate: avg()`
3. **`retail_1002` (hard, JOIN / multi-table logic error)** — List the sku of items with no sales.
   - Predicted: `SELECT items.sku FROM items JOIN sales ON items.id = sales.item_id WHERE sales.id IS NULL`
   - Gold: `SELECT i.sku FROM items i LEFT JOIN sales sa ON i.id = sa.item_id WHERE sa.id IS NULL`
4. **`education_1003` (hard, Subquery / set-op logic error)** — Compute the total credits (aliased as total) per title in courses, and return title and total ordered by total descending.
   - Predicted: `SELECT title , sum(credits) FROM courses GROUP BY title ORDER BY sum(credits) DESC`
   - Gold: `WITH s AS (SELECT title, SUM(credits) AS total FROM courses GROUP BY title) SELECT title, total FROM s ORDER BY total DESC`
5. **`travel_1004` (easy, ORDER BY / LIMIT / column mismatch)** — Show the first 10 rows from cities ordered by country ascending, then population descending.
   - Predicted: `SELECT name , country , population FROM cities ORDER BY country ASC , population DESC LIMIT 10`
   - Gold: `SELECT * FROM cities ORDER BY country ASC, population DESC LIMIT 10`
6. **`education_1006` (hard, Hallucinated column or table)** — List the name of students with no enrollments.
   - Predicted: `SELECT name FROM students EXCEPT SELECT name FROM enrollments`
   - Gold: `SELECT st.name FROM students st LEFT JOIN enrollments e ON st.id = e.student_id WHERE e.id IS NULL`
   - Error: `no such column: name`
7. **`retail_1011` (hard, Hallucinated column or table)** — What is the total sales.quantity for items records where items.sku is 'SKU2'?
   - Predicted: `SELECT sum(items.quantity) FROM items JOIN sales ON items.id = sales.item_id WHERE items.sku = "SKU2"`
   - Gold: `SELECT SUM(sa.quantity) FROM items i JOIN sales sa ON i.id = sa.item_id WHERE i.sku = 'SKU2'`
   - Error: `no such column: items.quantity`
8. **`education_1012` (hard, Subquery / set-op logic error)** — List the name of students who are enrolled in at least one course.
   - Predicted: `SELECT name FROM students`
   - Gold: `SELECT st.name FROM students st WHERE EXISTS (SELECT 1 FROM enrollments e WHERE e.student_id = st.id)`
