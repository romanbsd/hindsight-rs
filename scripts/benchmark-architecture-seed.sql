\set ON_ERROR_STOP on
DO $$ BEGIN
 IF EXISTS(SELECT 1 FROM banks) OR EXISTS(SELECT 1 FROM memory_units) OR EXISTS(SELECT 1 FROM memory_links) THEN RAISE EXCEPTION 'require an empty, disposable migrated database'; END IF;
END $$;
-- The write matrix uses one bank of each size. The default retains the full gate.
\if :{?write_fixture}
\set small_count 1
\set large_count 1
\set units 101000
\set fixture writes
\else
\set small_count 1000
\set large_count 10
\set units 2000000
\set fixture doc18
\endif
\timing on
SET statement_timeout = 0;
SET maintenance_work_mem = '256MB';
SET jit=off;
-- Every simulated bank reuses the same corpus. Compute its embeddings,
-- text, dates and search vectors once per unique unit, then copy the rows.
CREATE UNLOGGED TABLE bench_corpus AS
WITH topics AS (
    SELECT ARRAY['compiler','travel','garden','music','research','database','project','family','book','health','training','weather','meeting','finance','cooking','hiking'] AS words
)
SELECT n, ARRAY(SELECT (hashint8(n::bigint * 384 + d)::double precision / 2147483648.0)::real FROM generate_series(1,384) AS d)::vector(384) AS embedding,
       fmt.txt, fmt.at, (ARRAY['world','experience','observation'])[1+(n%3)] AS fact_type,
       to_tsvector('english',fmt.txt) AS search_vector
FROM generate_series(1,100000) AS n CROSS JOIN topics t
CROSS JOIN LATERAL (SELECT 'Notebook entry '||n||' discusses '||t.words[1+n%16]||' and '||t.words[1+(n/16)%16]||' using example details and observations.' AS txt, timestamptz '2025-01-01 00:00:00Z'+(n*37%525600)*interval '1 minute' AS at) fmt;
ALTER TABLE bench_corpus ADD PRIMARY KEY(n);
ANALYZE bench_corpus;
INSERT INTO banks(bank_id,name) SELECT 'small-'||lpad(n::text,4,'0'),'Small benchmark '||n FROM generate_series(1,:small_count)n;
INSERT INTO banks(bank_id,name) SELECT 'large-'||lpad(n::text,2,'0'),'Large benchmark '||n FROM generate_series(1,:large_count)n;
INSERT INTO memory_units(id,bank_id,text,embedding,occurred_start,occurred_end,mentioned_at,event_date,fact_type,search_vector,created_at,updated_at,consolidated_at)
SELECT md5(b.bank_id||':'||c.n)::uuid, b.bank_id, c.txt, c.embedding, c.at, c.at + interval '2 hours', c.at, c.at, c.fact_type, c.search_vector, c.at, c.at, c.at
FROM banks b JOIN bench_corpus c ON c.n<=CASE WHEN b.bank_id LIKE 'small-%' THEN 1000 ELSE 100000 END;
-- Same type peers, deterministic links. Two temporal and two semantic outgoing
-- edges per fact, modest density for link storage/recall measurement.
BEGIN;
-- Build exactly the migrated link indexes once after the bulk load. This is
-- restricted to the empty disposable fixture and all DDL is transactional.
CREATE TEMP TABLE bench_link_indexes AS
SELECT indexname,indexdef FROM pg_indexes WHERE schemaname='public' AND tablename='memory_links';
DO $$ BEGIN
 IF EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='public.memory_links'::regclass AND conindid<>0 AND contype IN ('p','u','x'))
 THEN RAISE EXCEPTION 'benchmark loader expects standalone link indexes'; END IF;
END $$;
SELECT format('DROP INDEX public.%I',indexname) FROM bench_link_indexes ORDER BY indexname \gexec
SET LOCAL session_replication_role='replica';
INSERT INTO memory_links(from_unit_id,to_unit_id,link_type,weight,bank_id)
SELECT md5(b.bank_id||':'||n)::uuid, md5(b.bank_id||':'||((n-1+o.delta+1000)%1000+1))::uuid, o.kind, o.weight,b.bank_id
FROM banks b CROSS JOIN generate_series(1,1000) n CROSS JOIN (VALUES (3,'temporal',.9::float8),(-3,'temporal',.9),(15,'semantic',.85),(-15,'semantic',.85)) o(delta,kind,weight)
WHERE b.bank_id LIKE 'small-%';
INSERT INTO memory_links(from_unit_id,to_unit_id,link_type,weight,bank_id)
SELECT md5(b.bank_id||':'||n)::uuid, md5(b.bank_id||':'||((n-1+o.delta+100000)%100000+1))::uuid, o.kind, o.weight,b.bank_id
FROM banks b CROSS JOIN generate_series(1,100000) n CROSS JOIN (VALUES (3,'temporal',.9::float8),(-3,'temporal',.9),(15,'semantic',.85),(-15,'semantic',.85)) o(delta,kind,weight)
WHERE b.bank_id LIKE 'large-%';
SET LOCAL session_replication_role='origin';
SELECT indexdef FROM bench_link_indexes ORDER BY indexname \gexec
DROP TABLE bench_link_indexes;
DO $$ BEGIN
 IF (SELECT count(*) FROM memory_links) <> 4 * (SELECT count(*) FROM memory_units) OR EXISTS (
  SELECT 1 FROM memory_links l LEFT JOIN memory_units f ON f.id=l.from_unit_id AND f.bank_id=l.bank_id
   LEFT JOIN memory_units t ON t.id=l.to_unit_id AND t.bank_id=l.bank_id
   LEFT JOIN banks b ON b.bank_id=l.bank_id
   WHERE f.id IS NULL OR t.id IS NULL OR b.bank_id IS NULL
 ) THEN RAISE EXCEPTION 'invalid fixture link count or endpoints'; END IF;
END $$;
COMMIT;
DROP TABLE bench_corpus;
VACUUM ANALYZE memory_units;
VACUUM ANALYZE memory_links;
CREATE TABLE hindsight_architecture_benchmark AS SELECT :'fixture'::text AS fixture, :units::bigint AS initial_units, 4*:units::bigint AS initial_links;
SELECT count(*),count(DISTINCT bank_id) FROM memory_units;
SELECT link_type,count(*) FROM memory_links GROUP BY link_type;
SELECT relname,pg_size_pretty(pg_total_relation_size(oid)) FROM pg_class WHERE relname IN ('memory_units','memory_links');
