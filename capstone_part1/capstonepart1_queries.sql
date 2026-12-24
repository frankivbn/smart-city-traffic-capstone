-- Task 1.1: check the row count
SELECT count(*) FROM traffic

-- Task 1.1: check the date RANG
SELECT min(date_time), max(date_time) from traffic

--Task 1.2: total traffic per year
SELECT strftime('%Y', date_time) as	year,
sum(traffic_volume) as total_volume
FROM	traffic
WHERE strftime ('%Y', date_time) BETWEEN '2012' AND '2017'
GROUP by	year
ORDER by year

-- Task 1.2: Check the number of records for each year
SELECT strftime('%Y', date_time) as	year,
count(*) AS	Total_Records
FROM traffic
group by	strftime('%Y', date_time)
ORDER by	year

-- Task 1.2: Calculate average hourly traffic volume by year
 
SELECT
    strftime('%Y', date_time) AS Year,
    ROUND(AVG(traffic_volume), 2) AS Average_Traffic
FROM traffic
WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
GROUP BY strftime('%Y', date_time)
ORDER BY Year;

-- Task 1.2: Calculate year-on-year traffic volume changes
 
WITH AnnualTraffic AS (
    SELECT
        strftime('%Y', date_time) AS Year,
        SUM(traffic_volume) AS Total_Traffic
    FROM traffic
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY strftime('%Y', date_time)
)
 
SELECT
    Year,
    Total_Traffic,
    LAG(Total_Traffic) OVER (ORDER BY Year) AS Previous_Year,
    ROUND(
        (Total_Traffic - LAG(Total_Traffic) OVER (ORDER BY Year)) * 100.0
        / LAG(Total_Traffic) OVER (ORDER BY Year),
        2
    ) AS YoY_Change_Percent
FROM AnnualTraffic
ORDER BY Year;

-- Task 1.3: Check temperature data for 2015–2017
 
SELECT
    strftime('%Y', date_time) AS Year,
    COUNT(*) AS Total_Records,
    ROUND(MIN(temp), 2) AS Min_Temp,
    ROUND(MAX(temp), 2) AS Max_Temp,
    ROUND(AVG(temp), 2) AS Avg_Temp
FROM traffic
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
GROUP BY strftime('%Y', date_time)
ORDER BY Year;

-- Task 1.3: Check temperature data for 2015–2017 in Celsius
 
SELECT
    strftime('%Y', date_time) AS Year,
    COUNT(*) AS Total_Records,
    ROUND(MIN(temp) - 273.15, 2) AS Min_Temp_C,
    ROUND(MAX(temp) - 273.15, 2) AS Max_Temp_C,
    ROUND(AVG(temp) - 273.15, 2) AS Avg_Temp_C
FROM traffic
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
GROUP BY strftime('%Y', date_time)
ORDER BY Year;

-- Task 1.3: Compare temperatures on New Year's Day and Labor Day (2015–2017)
 
SELECT
    strftime('%Y', date_time) AS Year,
    holiday AS Holiday,
    COUNT(*) AS Total_Records,
    ROUND(AVG(temp) - 273.15, 2) AS Avg_Temp_C
FROM traffic
WHERE holiday IN ('New Years Day', 'Labor Day')
    AND strftime('%Y', date_time) BETWEEN '2015' AND '2017'
GROUP BY Year, Holiday
ORDER BY Holiday, Year;

-- Task 1.3: Compare temperatures on actual holiday dates
 
SELECT
    strftime('%Y', date_time) AS Year,
    CASE
        WHEN strftime('%m-%d', date_time) = '01-01'
            THEN 'New Years Day'
        ELSE 'Labor Day'
    END AS Holiday,
    COUNT(*) AS Total_Records,
    ROUND(AVG(temp) - 273.15, 2) AS Avg_Temp_C
FROM traffic
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
AND (
    strftime('%m-%d', date_time) = '01-01'
    OR (
        strftime('%m', date_time) = '09'
        AND strftime('%w', date_time) = '1'
        AND CAST(strftime('%d', date_time) AS INTEGER) <= 7
    )
)
GROUP BY Year, Holiday
ORDER BY Holiday, Year;

-- Task 1.3: Check for duplicate timestamps
 
SELECT
    date_time,
    COUNT(*) AS Total_Records
FROM traffic
WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
GROUP BY date_time
HAVING COUNT(*) > 1
ORDER BY Total_Records DESC
LIMIT 10;

-- Task 1.3: Check temperature differences at duplicate timestamps
 
SELECT
    date_time,
    COUNT(*) AS Total_Records,
    COUNT(DISTINCT temp) AS Unique_Temperatures,
    ROUND(MIN(temp) - 273.15, 2) AS Min_Temp_C,
    ROUND(MAX(temp) - 273.15, 2) AS Max_Temp_C
FROM traffic
WHERE date_time BETWEEN '2015-01-01' AND '2017-12-31 23:59:59'
GROUP BY date_time
HAVING COUNT(*) > 1
ORDER BY Total_Records DESC
LIMIT 10;

-- Task 1.3: Calculate holiday temperatures using unique hourly timestamps
 
WITH HourlyTemps AS (
    SELECT
        date_time,
        AVG(temp) AS Avg_Temp_K
    FROM traffic
    WHERE strftime('%Y', date_time) BETWEEN '2015' AND '2017'
    GROUP BY date_time
)
 
SELECT
    strftime('%Y', date_time) AS Year,
    CASE
        WHEN strftime('%m-%d', date_time) = '01-01'
            THEN 'New Years Day'
        ELSE 'Labor Day'
    END AS Holiday,
    COUNT(*) AS Hours_Recorded,
    ROUND(AVG(Avg_Temp_K) - 273.15, 2) AS Avg_Temp_C
FROM HourlyTemps
WHERE strftime('%m-%d', date_time) = '01-01'
   OR (
       strftime('%m', date_time) = '09'
       AND strftime('%w', date_time) = '1'
       AND CAST(strftime('%d', date_time) AS INTEGER) <= 7
   )
GROUP BY Year, Holiday
ORDER BY Holiday, Year;

-- Task 2.1: Calculate mean, median, and range of traffic volume
 
WITH t AS (
  SELECT CAST(traffic_volume AS REAL) AS v FROM traffic
)
SELECT
  ROUND(AVG(v), 2) AS mean,
  (SELECT AVG(v) FROM (
     SELECT v FROM t ORDER BY v
     LIMIT 2 - (SELECT COUNT(*) FROM t) % 2
     OFFSET (SELECT (COUNT(*) - 1) / 2 FROM t)
  )) AS median,
  MAX(v) - MIN(v) AS range
FROM t;

-- Task 2.1: Calculate variance and standard deviation of traffic volume
WITH t AS (
  SELECT CAST(traffic_volume AS REAL) AS v FROM traffic
),
m AS (
  SELECT AVG(v) AS mean FROM t
)
SELECT
  ROUND(AVG((v - mean) * (v - mean)), 2) AS variance,
  ROUND(SQRT(AVG((v - mean) * (v - mean))), 2) AS std_dev
FROM t, m;

-- Task 2.2: Calculate correlation between temperature (°C) and traffic volume (excluding 0K errors)
WITH t AS (
  SELECT CAST(temp AS REAL) - 273.15 AS x, CAST(traffic_volume AS REAL) AS y
  FROM traffic
  WHERE CAST(temp AS REAL) > 0
)
SELECT
  ROUND(
    (AVG(x*y) - AVG(x)*AVG(y)) /
    (SQRT(AVG(x*x) - AVG(x)*AVG(x)) * SQRT(AVG(y*y) - AVG(y)*AVG(y))),
  4) AS correlation
FROM t;

-- Task 3.1: Calculate the probability of congestion (traffic volume > 5,500)
SELECT
  SUM(CAST(traffic_volume AS REAL) > 5500) AS congested_hours,
  COUNT(*) AS total_hours,
  ROUND(AVG(CAST(traffic_volume AS REAL) > 5500), 4) AS p_congestion
FROM traffic;

-- Task 3.1: Calculate the probability of clear weather
SELECT
  SUM(weather_main = 'Clear') AS clear_hours,
  COUNT(*) AS total_hours,
  ROUND(AVG(weather_main = 'Clear'), 4) AS p_clear
FROM traffic;

-- Task 3.1: Calculate the probability of congestion and clear weather
SELECT
  SUM(CAST(traffic_volume AS REAL) > 5500 AND weather_main = 'Clear') AS congested_clear_hours,
  COUNT(*) AS total_hours,
  ROUND(AVG(CAST(traffic_volume AS REAL) > 5500 AND weather_main = 'Clear'), 4) AS p_congestion_and_clear
FROM traffic;

-- Task 3.2: Calculate the probability of clear weather given congestion
SELECT
  SUM(weather_main = 'Clear') AS congested_clear_hours,
  COUNT(*) AS congested_hours,
  ROUND(AVG(weather_main = 'Clear'), 4) AS p_clear_given_congestion
FROM traffic
WHERE CAST(traffic_volume AS REAL) > 5500;

-- Task 3.2: Calculate the probability of high temperature (> 292K) given congestion
SELECT
  SUM(CAST(temp AS REAL) > 292) AS congested_hot_hours,
  COUNT(*) AS congested_hours,
  ROUND(AVG(CAST(temp AS REAL) > 292), 4) AS p_high_temp_given_congestion
FROM traffic
WHERE CAST(traffic_volume AS REAL) > 5500 AND CAST(temp AS REAL) > 0;

-- Task 3.2: Count congested and non-congested hours in clear and cloudy weather
SELECT
  weather_main,
  SUM(CAST(traffic_volume AS REAL) > 5500) AS congested,
  SUM(CAST(traffic_volume AS REAL) <= 5500) AS not_congested
FROM traffic
WHERE weather_main IN ('Clear', 'Clouds')
GROUP BY weather_main;