-- PostgreSQL 18, pg_trgm installed. Everything except the session's extension
-- is temporary. Run: psql -X -v ON_ERROR_STOP=1 -f scripts/benchmark-http-pass2.sql
\set ON_ERROR_STOP on
SET jit=off;
CREATE TEMP TABLE units(id int PRIMARY KEY, bank_id int, fact_type text, mentioned_at timestamp, created_at timestamp, updated_at timestamp, consolidated_at timestamp, failed_at timestamp, sources int[], tags int[], body text);
INSERT INTO units SELECT i,i%4,CASE WHEN i%5=0 THEN 'observation' WHEN i%3=0 THEN 'experience' ELSE 'world' END,
  CASE WHEN i%19<>0 THEN timestamp '2026-01-01'+i/16*interval '1 second' END,
  timestamp '2026-01-01'+i/8*interval '1 second',timestamp '2026-01-01'+i/8*interval '1 second',
  CASE WHEN i%3=0 THEN now() END,CASE WHEN i%31=0 THEN now() END,
  CASE WHEN i%5=0 THEN ARRAY[i-4,i-8,i-12] ELSE '{}' END,ARRAY[i%3],repeat(md5(i::text),12)
  FROM generate_series(1,120000)i;
CREATE INDEX ON units(bank_id);
CREATE INDEX ON units(bank_id,fact_type,mentioned_at) WHERE mentioned_at IS NOT NULL;
CREATE INDEX ON units(bank_id,updated_at DESC);
CREATE TEMP TABLE entities(id int PRIMARY KEY,bank_id int,name text,metadata jsonb,mention_count int,last_seen timestamp);
INSERT INTO entities SELECT i,i%4,'entity-'||i%1000,jsonb_build_object('metadata',repeat(md5(i::text),16)),i%70,timestamp '2026-01-01'+i/8*interval '1 second' FROM generate_series(1,16000)i;
CREATE INDEX ON entities(bank_id);
CREATE TEMP TABLE links(unit_id int,entity_id int,PRIMARY KEY(unit_id,entity_id));
INSERT INTO links SELECT i,((i+4*j*17)%16000)+CASE WHEN i%16000=0 THEN 4 ELSE 0 END FROM generate_series(1,120000)i CROSS JOIN generate_series(1,3)j WHERE i%20<>5 ON CONFLICT DO NOTHING;
CREATE INDEX ON links(entity_id,unit_id);
CREATE TEMP TABLE docs(id text PRIMARY KEY,bank_id int,created_at timestamp,updated_at timestamp,content text,tags text[]);
INSERT INTO docs SELECT 'doc-'||i,i%4,timestamp '2026-01-01'+i/8*interval '1 second',
  timestamp '2026-01-01'+i/16*interval '1 second',
  repeat(md5(i::text),CASE WHEN i%10=0 THEN 96 ELSE 16 END) || CASE WHEN i%997=0 THEN ' distinctive %_ literal' ELSE '' END,
  ARRAY['harness:'||i%20,'topic:'||i%10] FROM generate_series(1,40000)i;
CREATE INDEX ON docs(bank_id,updated_at DESC,created_at DESC,id);
CREATE TEMP TABLE models(id int PRIMARY KEY,bank_id int,refreshed_at timestamp,priority int,created_at timestamp,active boolean,content text,tags int[]);
INSERT INTO models SELECT i,i%4,timestamp '2026-01-01'+i/8*interval '1 second',i%5,timestamp '2026-01-01'+i/16*interval '1 second',i%3<>0,repeat(md5(i::text),64),ARRAY[i%3] FROM generate_series(1,20000)i;
CREATE INDEX ON models(bank_id);
CREATE TEMP TABLE banks(id int PRIMARY KEY,created_at timestamp,config jsonb);
INSERT INTO banks SELECT i,timestamp '2026-01-01'+i*interval '1 second',jsonb_build_object('name',repeat(md5(i::text),32)) FROM generate_series(1,1000)i;
CREATE TEMP TABLE bank_units(bank_id int,updated_at timestamp);
INSERT INTO bank_units SELECT i%1000+1,timestamp '2026-01-01'+i*interval '1 second' FROM generate_series(1,200000)i;
CREATE INDEX ON bank_units(bank_id,updated_at DESC);
CREATE TEMP TABLE bank_docs(bank_id int,created_at timestamp,updated_at timestamp);
INSERT INTO bank_docs SELECT i%1000+1,timestamp '2026-01-01'+i*interval '1 second',timestamp '2026-01-01'+i*interval '2 second' FROM generate_series(1,50000)i;
CREATE INDEX ON bank_docs(bank_id,updated_at DESC,created_at DESC);
ANALYZE units; ANALYZE entities; ANALYZE links; ANALYZE docs; ANALYZE models; ANALYZE banks; ANALYZE bank_units; ANALYZE bank_docs;

CREATE FUNCTION pg_temp.compare(label text, a text, b text, n int DEFAULT 7)
RETURNS TABLE(test text, baseline_ms numeric,candidate_ms numeric) LANGUAGE plpgsql AS $$
DECLARE x jsonb; y jsonb; st timestamptz; i int; old double precision; new double precision; olds double precision[]:='{}'; news double precision[]:='{}';
BEGIN
  EXECUTE a INTO x; EXECUTE b INTO y;
  IF x IS DISTINCT FROM y THEN RAISE EXCEPTION 'parity failed: %',label; END IF;
  FOR i IN 1..n LOOP
    IF i%2=0 THEN
      st:=clock_timestamp(); EXECUTE a INTO x; old:=1000*extract(epoch FROM clock_timestamp()-st);
      st:=clock_timestamp(); EXECUTE b INTO y; new:=1000*extract(epoch FROM clock_timestamp()-st);
    ELSE
      st:=clock_timestamp(); EXECUTE b INTO y; new:=1000*extract(epoch FROM clock_timestamp()-st);
      st:=clock_timestamp(); EXECUTE a INTO x; old:=1000*extract(epoch FROM clock_timestamp()-st);
    END IF;
    olds:=array_append(olds,old); news:=array_append(news,new);
  END LOOP;
  RETURN QUERY SELECT label,
    round((SELECT percentile_cont(.5) WITHIN GROUP (ORDER BY v) FROM unnest(olds)v)::numeric,3),
    round((SELECT percentile_cont(.5) WITHIN GROUP (ORDER BY v) FROM unnest(news)v)::numeric,3);
END $$;

-- Scoped direct links are unique; only inherited links can duplicate a mention.
CREATE TEMP VIEW visible AS SELECT id,fact_type,sources,tags,coalesce(mentioned_at,created_at) seen_at FROM units WHERE bank_id=1 AND tags @> ARRAY[1];
CREATE TEMP VIEW old_mentions AS
 SELECT m.id unit_id,l.entity_id,m.seen_at FROM visible m JOIN links l ON l.unit_id=m.id
 UNION SELECT m.id,l.entity_id,m.seen_at FROM visible m JOIN units src ON src.id=ANY(m.sources) AND src.bank_id=1
 JOIN links l ON l.unit_id=src.id WHERE m.fact_type='observation' AND (src.tags @> m.tags OR src.tags <@ m.tags) AND NOT EXISTS(SELECT 1 FROM links d WHERE d.unit_id=m.id);
CREATE TEMP VIEW new_mentions AS
 SELECT m.id unit_id,l.entity_id,m.seen_at FROM visible m JOIN links l ON l.unit_id=m.id
 UNION ALL SELECT DISTINCT m.id,l.entity_id,m.seen_at FROM visible m JOIN units src ON src.id=ANY(m.sources) AND src.bank_id=1
 JOIN links l ON l.unit_id=src.id WHERE m.fact_type='observation' AND (src.tags @> m.tags OR src.tags <@ m.tags) AND NOT EXISTS(SELECT 1 FROM links d WHERE d.unit_id=m.id);
SELECT * FROM pg_temp.compare('12 scoped entity detail',
 $$SELECT to_jsonb(p) FROM (SELECT e.id,count(*) n,min(seen_at) first_seen,max(seen_at) last_seen FROM entities e JOIN old_mentions m ON m.entity_id=e.id WHERE e.bank_id=1 AND e.id=69 GROUP BY e.id)p$$,
 $$SELECT to_jsonb(p) FROM (SELECT e.id,count(*) n,min(seen_at) first_seen,max(seen_at) last_seen FROM entities e JOIN new_mentions m ON m.entity_id=e.id WHERE e.bank_id=1 AND e.id=69 GROUP BY e.id)p$$);
SELECT * FROM pg_temp.compare('12 explicit scoped entity predicate',
 $$SELECT to_jsonb(p) FROM (SELECT e.id,count(*) n,min(seen_at) first_seen,max(seen_at) last_seen FROM entities e JOIN old_mentions m ON m.entity_id=e.id WHERE e.bank_id=1 AND e.id=69 GROUP BY e.id)p$$,
 $$WITH target AS (
 SELECT m.id unit_id,l.entity_id,m.seen_at FROM visible m JOIN links l ON l.unit_id=m.id WHERE l.entity_id=69
 UNION ALL SELECT DISTINCT m.id,l.entity_id,m.seen_at FROM visible m JOIN units src ON src.id=ANY(m.sources) AND src.bank_id=1
 JOIN links l ON l.unit_id=src.id WHERE l.entity_id=69 AND m.fact_type='observation' AND (src.tags @> m.tags OR src.tags <@ m.tags) AND NOT EXISTS(SELECT 1 FROM links d WHERE d.unit_id=m.id))
 SELECT to_jsonb(p) FROM (SELECT e.id,count(*) n,min(seen_at) first_seen,max(seen_at) last_seen FROM entities e JOIN target m ON m.entity_id=e.id WHERE e.bank_id=1 AND e.id=69 GROUP BY e.id)p$$);
SELECT * FROM pg_temp.compare('12 scoped entity page union only',
 $$WITH f AS(SELECT e.id,e.name,e.metadata,count(*) n,max(m.seen_at) last_seen FROM entities e JOIN old_mentions m ON m.entity_id=e.id WHERE e.bank_id=1 GROUP BY e.id,e.name,e.metadata) SELECT jsonb_build_array((SELECT count(*) FROM f),(SELECT jsonb_agg(to_jsonb(p) ORDER BY n DESC,last_seen DESC,id) FROM(SELECT * FROM f ORDER BY n DESC,last_seen DESC,id LIMIT 100)p))$$,
 $$WITH f AS(SELECT e.id,e.name,e.metadata,count(*) n,max(m.seen_at) last_seen FROM entities e JOIN new_mentions m ON m.entity_id=e.id WHERE e.bank_id=1 GROUP BY e.id,e.name,e.metadata) SELECT jsonb_build_array((SELECT count(*) FROM f),(SELECT jsonb_agg(to_jsonb(p) ORDER BY n DESC,last_seen DESC,id) FROM(SELECT * FROM f ORDER BY n DESC,last_seen DESC,id LIMIT 100)p))$$);
SELECT * FROM pg_temp.compare('12 scoped entity page',
 $$WITH f AS (SELECT e.id,e.name,e.metadata,count(*) n,max(m.seen_at) last_seen FROM entities e JOIN old_mentions m ON m.entity_id=e.id WHERE e.bank_id=1 GROUP BY e.id,e.name,e.metadata) SELECT jsonb_build_array((SELECT count(*) FROM f),(SELECT jsonb_agg(to_jsonb(p) ORDER BY n DESC,last_seen DESC,id) FROM (SELECT * FROM f ORDER BY n DESC,last_seen DESC,id LIMIT 100)p))$$,
 $$WITH stats AS (SELECT entity_id,count(*) n,max(seen_at) last_seen FROM new_mentions GROUP BY entity_id),f AS (SELECT e.id,e.name,e.metadata,s.n,s.last_seen FROM stats s JOIN entities e ON e.id=s.entity_id WHERE e.bank_id=1) SELECT jsonb_build_array((SELECT count(*) FROM f),(SELECT jsonb_agg(to_jsonb(p) ORDER BY n DESC,last_seen DESC,id) FROM (SELECT * FROM f ORDER BY n DESC,last_seen DESC,id LIMIT 100)p))$$);
SELECT * FROM pg_temp.compare('12 scoped entity graph',
 $$WITH mentions AS MATERIALIZED (SELECT * FROM old_mentions),p AS (SELECT a.entity_id a,b.entity_id b,count(*) n,max(a.seen_at) last FROM mentions a JOIN mentions b ON a.unit_id=b.unit_id AND b.entity_id>a.entity_id GROUP BY a.entity_id,b.entity_id),stats AS (SELECT entity_id,count(*) n FROM mentions GROUP BY entity_id),f AS (SELECT p.*,s1.n n1,s2.n n2 FROM p JOIN stats s1 ON s1.entity_id=p.a JOIN stats s2 ON s2.entity_id=p.b JOIN entities a ON a.id=p.a JOIN entities b ON b.id=p.b WHERE a.bank_id=1 AND b.bank_id=1 ORDER BY p.n DESC,p.last DESC,p.a,p.b LIMIT 100) SELECT jsonb_agg(to_jsonb(f) ORDER BY n DESC,last DESC,a,b) FROM f$$,
 $$WITH mentions AS MATERIALIZED (SELECT * FROM new_mentions),p AS (SELECT a.entity_id a,b.entity_id b,count(*) n,max(a.seen_at) last FROM mentions a JOIN mentions b ON a.unit_id=b.unit_id AND b.entity_id>a.entity_id GROUP BY a.entity_id,b.entity_id),selected AS (SELECT p.* FROM p JOIN entities a ON a.id=p.a JOIN entities b ON b.id=p.b WHERE a.bank_id=1 AND b.bank_id=1 ORDER BY p.n DESC,p.last DESC,p.a,p.b LIMIT 100),ids AS (SELECT a id FROM selected UNION SELECT b FROM selected),stats AS (SELECT entity_id,count(*) n FROM mentions JOIN ids ON ids.id=entity_id GROUP BY entity_id),f AS (SELECT p.*,s1.n n1,s2.n n2 FROM selected p JOIN stats s1 ON s1.entity_id=p.a JOIN stats s2 ON s2.entity_id=p.b) SELECT jsonb_agg(to_jsonb(f) ORDER BY n DESC,last DESC,a,b) FROM f$$);

SELECT * FROM pg_temp.compare('13 model page server',
 $$SELECT jsonb_build_array((SELECT count(*) FROM models WHERE bank_id=1 AND tags @> ARRAY[1]),(SELECT jsonb_agg(id ORDER BY refreshed_at DESC,id DESC) FROM (SELECT id,refreshed_at FROM models WHERE bank_id=1 AND tags @> ARRAY[1] ORDER BY refreshed_at DESC,id DESC LIMIT 100)p))$$,
 $$WITH filtered AS NOT MATERIALIZED (SELECT id,refreshed_at FROM models WHERE bank_id=1 AND tags @> ARRAY[1]),page AS (SELECT * FROM filtered ORDER BY refreshed_at DESC,id DESC LIMIT 100) SELECT jsonb_build_array(max(c.total),jsonb_agg(p.id ORDER BY p.refreshed_at DESC,p.id DESC) FILTER(WHERE p.id IS NOT NULL)) FROM (SELECT count(*) total FROM filtered)c LEFT JOIN page p ON true$$);
SELECT * FROM pg_temp.compare('13 directive page server',
 $$SELECT jsonb_build_array((SELECT count(*) FROM models WHERE bank_id=1 AND active),(SELECT jsonb_agg(id ORDER BY priority DESC,created_at DESC,id DESC) FROM (SELECT id,priority,created_at FROM models WHERE bank_id=1 AND active ORDER BY priority DESC,created_at DESC,id DESC LIMIT 100)p))$$,
 $$WITH filtered AS NOT MATERIALIZED (SELECT id,priority,created_at FROM models WHERE bank_id=1 AND active),page AS (SELECT * FROM filtered ORDER BY priority DESC,created_at DESC,id DESC LIMIT 100) SELECT jsonb_build_array(max(c.total),jsonb_agg(p.id ORDER BY p.priority DESC,p.created_at DESC,p.id DESC) FILTER (WHERE p.id IS NOT NULL)) FROM (SELECT count(*) total FROM filtered)c LEFT JOIN page p ON true$$);
SELECT * FROM pg_temp.compare('13 bank page server',
 $$WITH candidates AS (SELECT b.*,(SELECT max(created_at) FROM bank_docs WHERE bank_id=b.id) last_doc,greatest((SELECT max(updated_at) FROM bank_docs WHERE bank_id=b.id),(SELECT max(updated_at) FROM bank_units WHERE bank_id=b.id)) last_write FROM banks b),page AS(SELECT * FROM candidates ORDER BY coalesce(last_write,created_at) DESC,id LIMIT 100) SELECT jsonb_build_array((SELECT count(*) FROM banks),jsonb_agg(jsonb_build_array(id,last_doc,last_write,config) ORDER BY coalesce(last_write,created_at) DESC,id)) FROM page$$,
 $$WITH candidates AS (SELECT b.id,b.created_at,greatest((SELECT max(updated_at) FROM bank_docs WHERE bank_id=b.id),(SELECT max(updated_at) FROM bank_units WHERE bank_id=b.id)) last_write FROM banks b),page AS(SELECT * FROM candidates ORDER BY coalesce(last_write,created_at) DESC,id LIMIT 100) SELECT jsonb_build_array((SELECT count(*) FROM banks),jsonb_agg(jsonb_build_array(p.id,(SELECT max(created_at) FROM bank_docs WHERE bank_id=p.id),last_write,b.config) ORDER BY coalesce(last_write,p.created_at) DESC,p.id)) FROM page p JOIN banks b USING(id)$$);

SELECT * FROM pg_temp.compare('14 bank fact stats',
 $$SELECT jsonb_build_array((SELECT jsonb_object_agg(fact_type,n) FROM(SELECT fact_type,count(*) n FROM units WHERE bank_id=1 GROUP BY fact_type)f),max(consolidated_at),max(updated_at),count(*) FILTER(WHERE consolidated_at IS NULL AND failed_at IS NULL AND fact_type IN ('world','experience')),count(*) FILTER(WHERE failed_at IS NOT NULL AND fact_type IN ('world','experience'))) FROM units WHERE bank_id=1$$,
 $$WITH f AS (SELECT fact_type,count(*) n,max(consolidated_at) consolidated,max(updated_at) updated,count(*) FILTER(WHERE consolidated_at IS NULL AND failed_at IS NULL AND fact_type IN ('world','experience')) pending,count(*) FILTER(WHERE failed_at IS NOT NULL AND fact_type IN ('world','experience')) failed FROM units WHERE bank_id=1 GROUP BY fact_type) SELECT jsonb_build_array(jsonb_object_agg(fact_type,n),max(consolidated),max(updated),sum(pending),sum(failed)) FROM f$$);
SELECT * FROM pg_temp.compare('14 dashboard document count and harness groups',
 $$SELECT jsonb_build_array((SELECT count(*) FROM docs WHERE bank_id=1),(SELECT jsonb_object_agg(tag,n) FROM (SELECT tag,count(*) n FROM docs,unnest(tags) tag WHERE bank_id=1 AND tag LIKE 'harness:%' GROUP BY tag)t))$$,
 $$WITH filtered AS MATERIALIZED (SELECT tags FROM docs WHERE bank_id=1) SELECT jsonb_build_array((SELECT count(*) FROM filtered),(SELECT jsonb_object_agg(tag,n) FROM (SELECT tag,count(*) n FROM filtered,unnest(tags)tag WHERE tag LIKE 'harness:%' GROUP BY tag)t))$$);
SELECT * FROM pg_temp.compare('14 timeseries coalesced timestamp',
 $$SELECT jsonb_agg(to_jsonb(p) ORDER BY bucket) FROM(SELECT date_trunc('minute',coalesce(mentioned_at,created_at)) bucket,count(*) n FROM units WHERE bank_id=1 AND coalesce(mentioned_at,created_at)>='2026-01-01 01:30' GROUP BY bucket)p$$,
 $$SELECT jsonb_agg(to_jsonb(p) ORDER BY bucket) FROM(SELECT date_trunc('minute',ts) bucket,count(*) n FROM (SELECT mentioned_at ts FROM units WHERE bank_id=1 AND mentioned_at>='2026-01-01 01:30' UNION ALL SELECT created_at FROM units WHERE bank_id=1 AND mentioned_at IS NULL AND created_at>='2026-01-01 01:30')f GROUP BY bucket)p$$);

-- Compare identical data with and without additional indexes, including writes.
CREATE TEMP TABLE units_indexed(LIKE units INCLUDING ALL);
INSERT INTO units_indexed SELECT * FROM units;
CREATE INDEX units_http_order ON units_indexed(bank_id,mentioned_at DESC NULLS LAST,created_at DESC,id);
CREATE TEMP TABLE entities_indexed(LIKE entities INCLUDING ALL);
INSERT INTO entities_indexed SELECT * FROM entities;
CREATE INDEX entities_http_order ON entities_indexed(bank_id,mention_count DESC,last_seen DESC,id);
CREATE TEMP TABLE docs_indexed(LIKE docs INCLUDING ALL);
INSERT INTO docs_indexed SELECT * FROM docs;
CREATE INDEX docs_search_id ON docs_indexed USING gin(lower(id) gin_trgm_ops);
CREATE INDEX docs_search_text ON docs_indexed USING gin(lower(content) gin_trgm_ops);
ANALYZE units_indexed; ANALYZE entities_indexed; ANALYZE docs_indexed;
SELECT * FROM pg_temp.compare('15 memory default order',
 $$SELECT jsonb_agg(id ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id) FROM(SELECT id,mentioned_at,created_at FROM units WHERE bank_id=1 ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id LIMIT 100 OFFSET 5000)p$$,
 $$SELECT jsonb_agg(id ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id) FROM(SELECT id,mentioned_at,created_at FROM units_indexed WHERE bank_id=1 ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id LIMIT 100 OFFSET 5000)p$$);
SELECT * FROM pg_temp.compare('15 memory first page with count',
 $$SELECT jsonb_build_array((SELECT count(*) FROM units WHERE bank_id=1),jsonb_agg(id ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id)) FROM(SELECT id,mentioned_at,created_at FROM units WHERE bank_id=1 ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id LIMIT 100)p$$,
 $$SELECT jsonb_build_array((SELECT count(*) FROM units_indexed WHERE bank_id=1),jsonb_agg(id ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id)) FROM(SELECT id,mentioned_at,created_at FROM units_indexed WHERE bank_id=1 ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id LIMIT 100)p$$);
SELECT * FROM pg_temp.compare('15 entity default order',
 $$SELECT jsonb_agg(id ORDER BY mention_count DESC,last_seen DESC,id) FROM(SELECT id,mention_count,last_seen FROM entities WHERE bank_id=1 ORDER BY mention_count DESC,last_seen DESC,id LIMIT 100)p$$,
 $$SELECT jsonb_agg(id ORDER BY mention_count DESC,last_seen DESC,id) FROM(SELECT id,mention_count,last_seen FROM entities_indexed WHERE bank_id=1 ORDER BY mention_count DESC,last_seen DESC,id LIMIT 100)p$$);
SELECT * FROM pg_temp.compare('16 document deep keyset',
 $$SELECT jsonb_agg(id ORDER BY updated_at DESC,created_at DESC,id) FROM(SELECT id,created_at,updated_at FROM docs WHERE bank_id=1 AND (updated_at<'2026-01-01 00:06:30' OR (updated_at='2026-01-01 00:06:30' AND (created_at<'2026-01-01 00:13:00' OR(created_at='2026-01-01 00:13:00' AND id>'doc-6241')))) ORDER BY updated_at DESC,created_at DESC,id LIMIT 100)p$$,
 $$SELECT jsonb_agg(id ORDER BY updated_at DESC,created_at DESC,id) FROM(SELECT id,created_at,updated_at FROM docs WHERE bank_id=1 AND updated_at<='2026-01-01 00:06:30' AND (updated_at<'2026-01-01 00:06:30' OR (updated_at='2026-01-01 00:06:30' AND (created_at<'2026-01-01 00:13:00' OR(created_at='2026-01-01 00:13:00' AND id>'doc-6241')))) ORDER BY updated_at DESC,created_at DESC,id LIMIT 100)p$$);
SELECT * FROM pg_temp.compare('16 literal search index',
 $$SELECT jsonb_agg(id ORDER BY id) FROM docs WHERE bank_id=1 AND (strpos(lower(id),lower('distinctive %_'))>0 OR strpos(lower(content),lower('distinctive %_'))>0)$$,
 $$SELECT jsonb_agg(id ORDER BY id) FROM docs_indexed WHERE bank_id=1 AND (lower(id) LIKE '%distinctive \%\_%' OR lower(content) LIKE '%distinctive \%\_%')$$);
SELECT * FROM pg_temp.compare('16 short literal search index',
 $$SELECT jsonb_agg(id ORDER BY id) FROM docs WHERE bank_id=1 AND (strpos(lower(id),'a')>0 OR strpos(lower(content),'a')>0)$$,
 $$SELECT jsonb_agg(id ORDER BY id) FROM docs_indexed WHERE bank_id=1 AND (lower(id) LIKE '%a%' OR lower(content) LIKE '%a%')$$);

CREATE FUNCTION pg_temp.write_trial(target regclass,category text) RETURNS double precision LANGUAGE plpgsql AS $$
DECLARE start_time timestamptz:=clock_timestamp();
BEGIN
 IF category='units' THEN
   EXECUTE format('INSERT INTO %s SELECT id+1000000,bank_id,fact_type,mentioned_at,created_at,updated_at,consolidated_at,failed_at,sources,tags,body FROM %s WHERE id BETWEEN 1 AND 1000',target,target);
   EXECUTE format('UPDATE %s SET mentioned_at=coalesce(mentioned_at,created_at)+interval ''1 second'',updated_at=updated_at+interval ''1 second'' WHERE id>1000000',target);
   EXECUTE format('DELETE FROM %s WHERE id>1000000',target);
 ELSIF category='entities' THEN
   EXECUTE format('INSERT INTO %s SELECT id+1000000,bank_id,name,metadata,mention_count,last_seen FROM %s WHERE id BETWEEN 1 AND 1000',target,target);
   EXECUTE format('UPDATE %s SET mention_count=mention_count+1,last_seen=last_seen+interval ''1 second'' WHERE id>1000000',target);
   EXECUTE format('DELETE FROM %s WHERE id>1000000',target);
 ELSE
   EXECUTE format('INSERT INTO %s SELECT ''bench-''||id,bank_id,created_at,updated_at,content,tags FROM %s WHERE id LIKE ''doc-1%%'' LIMIT 1000',target,target);
   EXECUTE format('UPDATE %s SET content=content||''test'',updated_at=updated_at+interval ''1 second'' WHERE id LIKE ''bench-%%''',target);
   EXECUTE format('DELETE FROM %s WHERE id LIKE ''bench-%%''',target);
 END IF;
 RETURN 1000*extract(epoch FROM clock_timestamp()-start_time);
END $$;
CREATE TEMP TABLE writes(category text,base double precision,indexed double precision);
DO $$
DECLARE i int; category text; a double precision; b double precision;
BEGIN
 FOREACH category IN ARRAY ARRAY['units','entities','docs'] LOOP
  FOR i IN 1..9 LOOP
    IF i%2=0 THEN
      a:=pg_temp.write_trial(category::regclass,category);
      b:=pg_temp.write_trial((category||'_indexed')::regclass,category);
    ELSE
      b:=pg_temp.write_trial((category||'_indexed')::regclass,category);
      a:=pg_temp.write_trial(category::regclass,category);
    END IF;
    IF i>2 THEN INSERT INTO writes VALUES(category,a,b); END IF;
  END LOOP;
 END LOOP;
END $$;
SELECT category,round(percentile_cont(.5) WITHIN GROUP(ORDER BY base)::numeric,3) baseline_ms,
 round(percentile_cont(.5) WITHIN GROUP(ORDER BY indexed)::numeric,3) indexed_ms,
 round((100*(percentile_cont(.5) WITHIN GROUP(ORDER BY indexed/base)-1))::numeric,1) median_overhead_pct FROM writes GROUP BY category ORDER BY category;
SELECT pg_size_pretty(pg_relation_size('units_http_order')) AS memory_order,
 pg_size_pretty(pg_relation_size('entities_http_order')) AS entity_order,
 pg_size_pretty(pg_relation_size('docs_search_id')+pg_relation_size('docs_search_text')) AS literal_search;
