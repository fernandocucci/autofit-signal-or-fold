"""Build the flight-delay task for Autofit: a raw main table and three lookup tables.

Main table: one row per flight, schedule columns only (what you know when you buy the ticket).
Lookup tables, keyed by the flight id, hold only events that happened before the cutoff
(2 hours before the scheduled departure), so they cannot leak:
  previous_legs      the 3 legs the same aircraft flew before this flight
  origin_departures  each departure from the origin airport in the 2 hours before the cutoff
  dest_arrivals      each arrival at the destination airport in the 2 hours before the cutoff
Also writes handmade.csv: the 18 hand-made features of Door 1 for the same flights (the reference).

Usage: python src/flights_build.py <door01_data_dir> <out_dir> [first_month]   # 3 months from first_month (default 10); the last one validates
"""
import sys
import airportsdata, duckdb, pandas as pd

data, out = sys.argv[1], sys.argv[2]
N, SEED = 40_000, 0
M0 = int(sys.argv[3]) if len(sys.argv) > 3 else 10
VAL = M0 + 2
tz = pd.DataFrame([(k, v["tz"]) for k, v in airportsdata.load("IATA").items()], columns=["iata", "tz"])
con = duckdb.connect()
con.execute("INSTALL icu; LOAD icu; SET TimeZone='UTC'")
MIN = "INTERVAL 1 MINUTE"
con.execute(f"""
CREATE TABLE f AS
WITH raw AS (
  SELECT *, trim(replace(Origin, chr(0), '')) AS o, trim(replace(Dest, chr(0), '')) AS d,
         nullif(trim(replace(Tail_Number, chr(0), '')), '') AS tail
  FROM read_csv('{data}/2019.csv.gz', header=true, all_varchar=true)
  WHERE Cancelled = '0' AND DepDelay <> '' AND CAST(Month AS INT) BETWEEN {M0 - 1} AND {VAL}
), t AS (
  SELECT raw.*, timezone(tzo.tz, CAST(FlightDate AS TIMESTAMP)
           + (CAST(CRSDepTime AS INT) // 100 * 60 + CAST(CRSDepTime AS INT) % 100) * {MIN}) AS dep_sched
  FROM raw JOIN tz tzo ON tzo.iata = raw.o
)
SELECT row_number() OVER () AS id, CAST(FlightDate AS DATE) AS flight_date,
       CAST(Month AS TINYINT) AS month, CAST(DayofMonth AS TINYINT) AS day_of_month,
       CAST(DayOfWeek AS TINYINT) AS day_of_week, replace(Reporting_Airline, chr(0), '') AS airline,
       o AS origin, d AS dest, o || '-' || d AS route, tail,
       CAST(CRSDepTime AS SMALLINT) AS sched_dep_hhmm, CAST(CRSArrTime AS SMALLINT) AS sched_arr_hhmm,
       CAST(CRSElapsedTime AS SMALLINT) AS sched_minutes, CAST(Distance AS SMALLINT) AS distance_miles,
       CAST(CAST(DepDelay AS DOUBLE) AS INT) AS dep_delay, CAST(TRY_CAST(ArrDelay AS DOUBLE) AS INT) AS arr_delay,
       TRY_CAST(ArrDel15 AS DOUBLE)::TINYINT AS late15, dep_sched,
       dep_sched + CAST(CAST(DepDelay AS DOUBLE) AS INT) * {MIN} AS dep_act,
       dep_sched + CAST(CRSElapsedTime AS DOUBLE)::INT * {MIN} AS arr_sched,
       dep_sched + CAST(CRSElapsedTime AS DOUBLE)::INT * {MIN} + CAST(TRY_CAST(ArrDelay AS DOUBLE) AS INT) * {MIN} AS arr_act,
       dep_sched - 120 * {MIN} AS cutoff
FROM t;
-- the flights to predict: October to December, the December ones are the validation fold
CREATE TABLE m AS SELECT * FROM (SELECT * FROM f WHERE month BETWEEN {M0} AND {VAL} AND late15 IS NOT NULL ORDER BY hash(id + {SEED}) LIMIT {N}) ORDER BY dep_sched;
""")
rel = lambda col, ref: f"date_diff('minute', {ref}, {col})"
q = {
"flights": f"""SELECT id, month, day_of_month, day_of_week, airline, origin, dest, route, sched_dep_hhmm, sched_arr_hhmm,
              sched_minutes, distance_miles, late15, CASE WHEN month = {VAL} THEN 0 ELSE -1 END AS fold FROM m ORDER BY dep_sched""",
# times are minutes relative to this flight's scheduled departure (negative = before); empty = not yet happened at the cutoff
"previous_legs": f"""SELECT m.id, p.rn AS legs_back, p.origin AS leg_origin, p.dest AS leg_dest,
       {rel('p.dep_sched', 'm.dep_sched')} AS leg_sched_dep_min, {rel('p.arr_sched', 'm.dep_sched')} AS leg_sched_arr_min,
       CASE WHEN p.dep_act <= m.cutoff THEN {rel('p.dep_act', 'm.dep_sched')} END AS leg_actual_dep_min,
       CASE WHEN p.arr_act <= m.cutoff THEN {rel('p.arr_act', 'm.dep_sched')} END AS leg_actual_arr_min
     FROM m JOIN LATERAL (SELECT *, row_number() OVER (ORDER BY f.dep_sched DESC) AS rn FROM f
                          WHERE f.tail = m.tail AND f.dep_sched < m.dep_sched AND f.dep_sched >= m.dep_sched - INTERVAL 24 HOUR) p ON p.rn <= 3
     ORDER BY m.id, p.rn""",
"origin_departures": f"""SELECT m.id, {rel('m.cutoff', 'f.dep_act')} AS minutes_before_cutoff, f.dep_delay AS departure_delay_min, f.airline AS dep_airline
     FROM m JOIN f ON f.origin = m.origin AND f.dep_act <= m.cutoff AND f.dep_act > m.cutoff - INTERVAL 2 HOUR ORDER BY m.id""",
"dest_arrivals": f"""SELECT m.id, {rel('m.cutoff', 'f.arr_act')} AS minutes_before_cutoff, f.arr_delay AS arrival_delay_min, f.airline AS arr_airline
     FROM m JOIN f ON f.dest = m.dest AND f.arr_act <= m.cutoff AND f.arr_act > m.cutoff - INTERVAL 2 HOUR ORDER BY m.id""",
# Door 1's hand-made features, same logic as door01/prep.py but with exact 2-hour windows
"handmade": f"""
WITH inbound AS (SELECT id, lag(dest) OVER w AS p_dest, lag(dep_sched) OVER w AS p_dep_sched, lag(dep_act) OVER w AS p_dep_act,
         lag(arr_sched) OVER w AS p_arr_sched, lag(arr_act) OVER w AS p_arr_act, lag(dep_delay) OVER w AS p_dep_delay, lag(arr_delay) OVER w AS p_arr_delay
  FROM f WHERE tail IS NOT NULL WINDOW w AS (PARTITION BY tail ORDER BY dep_sched)),
ib AS (SELECT m.id, CASE WHEN i.p_dest IS DISTINCT FROM m.origin OR i.p_dep_sched < m.dep_sched - INTERVAL 24 HOUR THEN 'unknown'
         WHEN i.p_arr_act <= m.cutoff THEN 'landed' WHEN i.p_dep_act <= m.cutoff THEN 'airborne' ELSE 'not_departed' END AS inbound_status, i.* EXCLUDE (id)
  FROM m LEFT JOIN inbound i USING (id)),
od AS (SELECT m.id, count(*) AS n, avg(f.dep_delay) AS a FROM m JOIN f ON f.origin = m.origin AND f.dep_act <= m.cutoff AND f.dep_act > m.cutoff - INTERVAL 2 HOUR GROUP BY m.id),
da AS (SELECT m.id, count(*) AS n, avg(f.arr_delay) AS a FROM m JOIN f ON f.dest = m.dest AND f.arr_act <= m.cutoff AND f.arr_act > m.cutoff - INTERVAL 2 HOUR GROUP BY m.id)
SELECT m.id, ib.inbound_status,
       CASE ib.inbound_status WHEN 'landed' THEN ib.p_arr_delay WHEN 'airborne' THEN ib.p_dep_delay
            WHEN 'not_departed' THEN greatest(0, date_diff('minute', ib.p_dep_sched, m.cutoff)) END::INT AS inbound_delay,
       CASE WHEN ib.inbound_status <> 'unknown' THEN date_diff('minute', ib.p_arr_sched, m.dep_sched) END::INT AS turnaround_sched,
       coalesce(od.n, 0)::INT AS origin_deps_2h, round(od.a, 1) AS origin_dep_delay_2h,
       coalesce(da.n, 0)::INT AS dest_arrs_2h, round(da.a, 1) AS dest_arr_delay_2h
FROM m JOIN ib USING (id) LEFT JOIN od USING (id) LEFT JOIN da USING (id) ORDER BY m.dep_sched""",
}
# 30,000 other December flights that Autofit never sees: the held-out rows for the second opinion
con.execute(f"CREATE TABLE h AS SELECT * FROM (SELECT * FROM f WHERE month = {VAL} AND late15 IS NOT NULL AND id NOT IN (SELECT id FROM m) ORDER BY hash(id + {SEED}) LIMIT 30000) ORDER BY dep_sched")
import re
for name, sql in q.items():
    con.execute(f"COPY ({sql}) TO '{out}/{name}.csv' (HEADER)")
    hsql = re.sub(r"\bm\b(?=\.| JOIN| LEFT| ORDER| USING)", "h", sql).replace("FROM m ", "FROM h ").replace(f"CASE WHEN month = {VAL} THEN 0 ELSE -1 END AS fold", "0 AS fold")
    con.execute(f"COPY ({hsql}) TO '{out}/holdout_{name}.csv' (HEADER)")
    print(name, [con.sql(f"SELECT count(*) FROM read_csv('{out}/{x}{name}.csv')").fetchall()[0][0] for x in ("", "holdout_")], flush=True)
print(con.sql(f"SELECT fold, count(*) AS flights, round(avg(late15), 3) AS late_rate FROM read_csv('{out}/flights.csv') GROUP BY 1 ORDER BY 1"))
