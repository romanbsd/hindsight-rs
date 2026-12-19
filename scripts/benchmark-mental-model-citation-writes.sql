-- Run with PostgreSQL 18 psql against a disposable database. Both tables have
-- identical primary keys and JSON payloads; apply the actual migration only to
-- one table. All fixture objects and writes are rolled back.
\set ON_ERROR_STOP on
BEGIN;
CREATE SCHEMA hs_citation_write_bench;
SET LOCAL search_path = hs_citation_write_bench, public;
CREATE TABLE mental_models (
    bank_id text NOT NULL,
    id integer NOT NULL,
    reflect_response jsonb,
    last_refreshed_at timestamptz,
    PRIMARY KEY(bank_id,id)
);
INSERT INTO mental_models
SELECT 'bank',i,jsonb_build_object('based_on',jsonb_build_object('world',jsonb_agg(
    jsonb_build_object('id',md5((i*47+j)::text)::uuid,'text',repeat(md5(j::text)||' ',25)))),
    'trace', jsonb_build_object('details',repeat('trace ',100)))::jsonb,now()
FROM generate_series(1,600) i CROSS JOIN generate_series(1,40) j GROUP BY i;
CREATE TABLE baseline (LIKE mental_models INCLUDING ALL);
INSERT INTO baseline SELECT * FROM mental_models;
\ir ../migrations/0003_mental_model_citations.sql
ANALYZE mental_models;
ANALYZE baseline;

DO $$
DECLARE
    trial integer;
    path text;
    kind text;
    assignment text;
    started timestamptz;
    elapsed numeric;
    tables text[];
BEGIN
    FOREACH kind IN ARRAY ARRAY['metadata','failure','no-op','full'] LOOP
        assignment := CASE kind
            WHEN 'metadata' THEN 'last_refreshed_at=clock_timestamp()'
            WHEN 'failure' THEN 'reflect_response=reflect_response || ''{"outcome":"refresh_failed_error"}''::jsonb'
            WHEN 'no-op' THEN 'reflect_response=jsonb_build_object(''based_on'',reflect_response->''based_on'',''outcome'',''content_preserved_no_new_facts'')'
            ELSE 'reflect_response=jsonb_set(reflect_response,''{based_on,world,0,id}'',to_jsonb(md5((id+100000)::text)::uuid))' END;
        FOR trial IN 1..3 LOOP
            tables := CASE WHEN trial%2=1 THEN ARRAY['baseline','mental_models'] ELSE ARRAY['mental_models','baseline'] END;
            FOREACH path IN ARRAY tables LOOP
                started := clock_timestamp();
                EXECUTE format('UPDATE %I SET %s WHERE bank_id=''bank'' AND id BETWEEN $1 AND $2',path,assignment)
                    USING (trial-1)*100+1,trial*100;
                elapsed := 1000*extract(epoch FROM clock_timestamp()-started);
                RAISE NOTICE '% % % rows: % ms',kind,path,100,round(elapsed,3);
            END LOOP;
        END LOOP;
        IF EXISTS(SELECT 1 FROM mental_models m JOIN baseline b USING(bank_id,id)
            WHERE m.reflect_response IS DISTINCT FROM b.reflect_response
                OR m.hs_citation_ids IS DISTINCT FROM hs_model_citation_ids(b.reflect_response)) THEN
            RAISE EXCEPTION 'migration write parity failed for %',kind;
        END IF;
    END LOOP;
END $$;
ROLLBACK;
