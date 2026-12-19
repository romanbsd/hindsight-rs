-- Doc 09 paired PostgreSQL 18 benchmark. Run this with psql against a disposable
-- database. Every object and synthetic row is local to the transaction.
\set ON_ERROR_STOP on
BEGIN;
CREATE TEMP TABLE bench_citation_facts(bank_id text, id uuid, PRIMARY KEY(bank_id,id));
INSERT INTO bench_citation_facts
SELECT 'bank',md5(i::text)::uuid FROM generate_series(1,20000) i;

CREATE TEMP TABLE bench_citation_pages(
    bank_id text,id int,reflect_response jsonb,citations uuid[],PRIMARY KEY(bank_id,id)
);
INSERT INTO bench_citation_pages
SELECT 'bank',i,
       jsonb_build_object('based_on',jsonb_build_object('world',jsonb_agg(
           jsonb_build_object('id',md5(j::text)::uuid,'text',repeat('Grounded memory text ',30))))),
       array_agg(md5(j::text)::uuid)
FROM generate_series(1,1500) i
CROSS JOIN LATERAL (
    SELECT (i*37+k)%20000+1 j FROM generate_series(1,40) k
    UNION ALL SELECT 20001 WHERE i%60=0
    UNION ALL SELECT 20002 WHERE i%73=0
) items GROUP BY i;
CREATE INDEX ON bench_citation_pages USING gin(citations);
ANALYZE bench_citation_facts;
ANALYZE bench_citation_pages;

CREATE TEMP VIEW bench_prior_projection AS
SELECT id,ARRAY(
    SELECT DISTINCT item->>'id'
    FROM jsonb_each(CASE WHEN jsonb_typeof(p.reflect_response->'based_on')='object'
          THEN p.reflect_response->'based_on' ELSE '{}'::jsonb END) g(kind,entries)
    CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(g.entries)='array'
          THEN g.entries ELSE '[]'::jsonb END) item
    WHERE g.kind IN ('world','experience','observation','memories')
      AND jsonb_typeof(item->'id')='string'
) AS ids FROM bench_citation_pages p;
CREATE TEMP VIEW bench_normalized_missing AS
SELECT p.id FROM bench_citation_pages p
WHERE EXISTS(SELECT 1 FROM unnest(p.citations) item
    WHERE NOT EXISTS(SELECT 1 FROM bench_citation_facts f WHERE f.bank_id=p.bank_id AND f.id=item));
CREATE TEMP VIEW bench_indexed_recovery AS
SELECT p.id FROM bench_citation_pages p WHERE p.citations && ARRAY[md5('20001')::uuid]
    AND EXISTS(SELECT 1 FROM unnest(p.citations) item
        WHERE NOT EXISTS(SELECT 1 FROM bench_citation_facts f WHERE f.bank_id=p.bank_id AND f.id=item))
UNION ALL
SELECT p.id FROM bench_citation_pages p WHERE NOT (p.citations && ARRAY[md5('20001')::uuid])
    AND EXISTS(SELECT 1 FROM unnest(p.citations) item
        WHERE NOT EXISTS(SELECT 1 FROM bench_citation_facts f WHERE f.bank_id=p.bank_id AND f.id=item));

DO $$ BEGIN
    IF EXISTS(SELECT 1 FROM bench_prior_projection old JOIN bench_citation_pages p USING(id)
        WHERE NOT (old.ids::uuid[] @> p.citations AND p.citations @> old.ids::uuid[])) THEN
        RAISE EXCEPTION 'citation projection parity failure';
    END IF;
    IF EXISTS(SELECT * FROM bench_normalized_missing EXCEPT SELECT * FROM bench_indexed_recovery)
        OR EXISTS(SELECT * FROM bench_indexed_recovery EXCEPT SELECT * FROM bench_normalized_missing) THEN
        RAISE EXCEPTION 'reconciliation parity failure';
    END IF;
END $$;

\timing on
-- Discard displayed payloads while retaining transfer costs.
\o /dev/null
SELECT * FROM bench_prior_projection;
SELECT id,citations FROM bench_citation_pages;
SELECT id FROM bench_citation_pages;
SELECT id,citations FROM bench_citation_pages WHERE id>1425;
SELECT * FROM bench_prior_projection;
SELECT id,citations FROM bench_citation_pages;
SELECT id FROM bench_citation_pages;
SELECT id,citations FROM bench_citation_pages WHERE id>1425;
\o

SELECT count(*) AS complete_reconciliation FROM bench_normalized_missing;
SELECT count(*) AS indexed_with_recovery FROM bench_indexed_recovery;
SELECT count(*) AS newly_deleted_only FROM bench_citation_pages
WHERE citations && ARRAY[md5('20001')::uuid];
ROLLBACK;
