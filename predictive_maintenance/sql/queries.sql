-- Failures per machine
SELECT machine_id, SUM(failure) AS failures FROM readings GROUP BY machine_id ORDER BY failures DESC;
-- Daily operating trend
SELECT date(timestamp) AS day, AVG(temperature) AS temperature, AVG(vibration) AS vibration,
       SUM(failure) AS failures FROM readings GROUP BY day ORDER BY day;
-- Readings in the 24 hours before each failure compared with all others
WITH f AS (SELECT machine_id, timestamp AS failed_at FROM readings WHERE failure = 1)
SELECT EXISTS (SELECT 1 FROM f WHERE f.machine_id = r.machine_id
         AND r.timestamp >= datetime(f.failed_at, '-24 hours') AND r.timestamp < f.failed_at) AS pre_failure,
       AVG(temperature), AVG(vibration), AVG(pressure), AVG(rpm) FROM readings r GROUP BY pre_failure;
