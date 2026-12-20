-- PostgreSQL 18. Run with psql -X -v ON_ERROR_STOP=1 -f scripts/benchmark-http-reads.sql.
-- All fixtures are temporary; comparisons include order, ties, nulls and empty pages.
\set ON_ERROR_STOP on
SET jit=off;
CREATE TEMP TABLE docs(id int PRIMARY KEY, bank_id int, created_at timestamp, updated_at timestamp, content text);
INSERT INTO docs SELECT i, i%4, timestamp '2026-01-01'+(i/8)*interval '1 second',
    timestamp '2026-01-01'+(i/16)*interval '1 second', repeat(md5(i::text),16) FROM generate_series(1,40000) i;
CREATE INDEX ON docs(bank_id);
CREATE TEMP TABLE units(id int PRIMARY KEY, bank_id int, document_id int, mentioned_at timestamp, created_at timestamp, fact_type text, sources int[], tags int[], body text);
INSERT INTO units SELECT i, i%4, ((i-1)%40000)+1,
    CASE WHEN i%19<>0 THEN timestamp '2026-01-01'+(i/16)*interval '1 second' END,
    timestamp '2026-01-01'+(i/8)*interval '1 second',
    CASE WHEN i%5=0 THEN 'observation' ELSE 'world' END,
    CASE WHEN i%5=0 THEN ARRAY[i-4,i-8,i-12] ELSE '{}' END, ARRAY[i%3], repeat(md5(i::text),12)
    FROM generate_series(1,120000) i;
CREATE INDEX ON units(bank_id);
CREATE INDEX ON units(document_id);
CREATE INDEX ON units(bank_id,fact_type,mentioned_at) WHERE mentioned_at IS NOT NULL;
CREATE TEMP TABLE entities(id int PRIMARY KEY, bank_id int, canonical_name text);
INSERT INTO entities SELECT i, i%4, 'entity-'||i%1000 FROM generate_series(1,16000) i;
CREATE INDEX ON entities(bank_id);
CREATE TEMP TABLE links(unit_id int,entity_id int,PRIMARY KEY(unit_id,entity_id));
INSERT INTO links SELECT i, ((i+4*(j*17))%16000)+CASE WHEN i%16000=0 THEN 4 ELSE 0 END
    FROM generate_series(1,120000)i CROSS JOIN generate_series(1,3)j WHERE i%20<>5 ON CONFLICT DO NOTHING;
CREATE INDEX ON links(entity_id,unit_id);
CREATE TEMP TABLE ops(id int PRIMARY KEY, bank_id int, created_at timestamp, status text, kind text, payload jsonb, metadata jsonb);
INSERT INTO ops SELECT i,i%4,timestamp '2026-01-01'+(i/8)*interval '1 second',
    CASE WHEN i%3=0 THEN 'pending' ELSE 'completed' END,
    CASE WHEN i%5=0 THEN 'webhook_delivery' ELSE 'retain' END,
    jsonb_build_object('webhook_id',i%101,'body',repeat(md5(i::text),32)),
    jsonb_build_object('parent',i%17,'sub_batch_index',i,'items_count',32,'details',repeat(md5(i::text),32))
    FROM generate_series(1,100000)i;
CREATE INDEX ON ops(bank_id,created_at DESC);
CREATE INDEX ON ops(bank_id,status);
CREATE INDEX ON ops USING gin(metadata);
CREATE TEMP TABLE hooks(id int PRIMARY KEY, bank_id int, created_at timestamp, url text);
INSERT INTO hooks SELECT i,i%4,timestamp '2026-01-01'+(i/8)*interval '1 second','https://example.com/'||i FROM generate_series(1,4000)i;
CREATE INDEX ON hooks(bank_id);
ANALYZE docs; ANALYZE units; ANALYZE links; ANALYZE entities; ANALYZE ops; ANALYZE hooks;
CREATE FUNCTION pg_temp.measure(q text, n int) RETURNS numeric LANGUAGE plpgsql AS $$
DECLARE start_time timestamptz; samples double precision[] := '{}'; i int; r record;
BEGIN
  EXECUTE q INTO r;
  FOR i IN 1..n LOOP
    start_time:=clock_timestamp(); EXECUTE q INTO r;
    samples:=array_append(samples,1000*extract(epoch FROM clock_timestamp()-start_time));
  END LOOP;
  RETURN round((SELECT percentile_cont(.5) WITHIN GROUP (ORDER BY x) FROM unnest(samples)x)::numeric,3);
END $$;
CREATE FUNCTION pg_temp.compare(label text, a text, b text, n int) RETURNS TABLE(test text, baseline_ms numeric, candidate_ms numeric) LANGUAGE plpgsql AS $$
DECLARE x jsonb; y jsonb;
BEGIN
  EXECUTE a INTO x; EXECUTE b INTO y;
  IF x IS DISTINCT FROM y THEN RAISE EXCEPTION 'parity failed: %',label; END IF;
  RETURN QUERY SELECT label,pg_temp.measure(a,n),pg_temp.measure(b,n);
END $$;
SELECT * FROM pg_temp.compare('11 memory offset',
 $$WITH p AS (SELECT id,row_number() OVER(ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id) pos FROM units WHERE bank_id=1 ORDER BY pos LIMIT 100 OFFSET 5000) SELECT jsonb_agg(id ORDER BY pos) FROM p$$,
 $$WITH p AS (SELECT id,mentioned_at,created_at FROM units WHERE bank_id=1 ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id LIMIT 100 OFFSET 5000) SELECT jsonb_agg(id ORDER BY mentioned_at DESC NULLS LAST,created_at DESC,id) FROM p$$,11);
SELECT * FROM pg_temp.compare('11 document offset',
 $$WITH p AS (SELECT id,row_number() OVER(ORDER BY updated_at DESC,created_at DESC,id) pos FROM docs WHERE bank_id=1 ORDER BY pos LIMIT 100 OFFSET 2000) SELECT jsonb_agg(id ORDER BY pos) FROM p$$,
 $$WITH p AS (SELECT id,updated_at,created_at FROM docs WHERE bank_id=1 ORDER BY updated_at DESC,created_at DESC,id LIMIT 100 OFFSET 2000) SELECT jsonb_agg(id ORDER BY updated_at DESC,created_at DESC,id) FROM p$$,11);
CREATE TEMP TABLE page_units AS SELECT * FROM units WHERE bank_id=1 ORDER BY id DESC LIMIT 100;
SELECT * FROM pg_temp.compare('12 entity hydration',
 $$SELECT jsonb_agg(jsonb_build_array(m.id,(SELECT coalesce(jsonb_agg(e.canonical_name ORDER BY e.canonical_name,e.id),'[]') FROM entities e WHERE e.bank_id=m.bank_id AND EXISTS(SELECT 1 FROM links ue WHERE ue.entity_id=e.id AND (ue.unit_id=m.id OR (m.fact_type='observation' AND ue.unit_id=ANY(m.sources) AND NOT EXISTS(SELECT 1 FROM links d WHERE d.unit_id=m.id) AND EXISTS(SELECT 1 FROM units src WHERE src.id=ue.unit_id AND src.bank_id=m.bank_id AND (src.tags @> m.tags OR src.tags <@ m.tags))))))) ORDER BY m.id) FROM page_units m$$,
 $$SELECT jsonb_agg(jsonb_build_array(m.id,(SELECT coalesce(jsonb_agg(e.canonical_name ORDER BY e.canonical_name,e.id),'[]') FROM (SELECT entity_id FROM links WHERE unit_id=m.id UNION SELECT ue.entity_id FROM units src JOIN links ue ON ue.unit_id=src.id WHERE m.fact_type='observation' AND NOT EXISTS(SELECT 1 FROM links d WHERE d.unit_id=m.id) AND src.id=ANY(m.sources) AND src.bank_id=m.bank_id AND (src.tags @> m.tags OR src.tags <@ m.tags)) ids JOIN entities e ON e.id=ids.entity_id WHERE e.bank_id=m.bank_id)) ORDER BY m.id) FROM page_units m$$,5);
CREATE TEMP TABLE page_docs AS SELECT * FROM docs WHERE bank_id=1 ORDER BY updated_at DESC,created_at DESC,id LIMIT 100;
SELECT * FROM pg_temp.compare('12 document counts',
 $$SELECT jsonb_agg(jsonb_build_array(d.id,(SELECT count(*) FROM units m WHERE m.document_id=d.id AND m.bank_id=d.bank_id)) ORDER BY d.id) FROM page_docs d$$,
 $$WITH counts AS (SELECT m.document_id,count(*) n FROM units m JOIN page_docs d ON m.document_id=d.id AND m.bank_id=d.bank_id GROUP BY m.document_id) SELECT jsonb_agg(jsonb_build_array(d.id,coalesce(c.n,0)) ORDER BY d.id) FROM page_docs d LEFT JOIN counts c ON c.document_id=d.id$$,11);
SELECT * FROM pg_temp.compare('13 operations count/page (server work)',
 $$SELECT jsonb_build_array((SELECT count(*) FROM ops WHERE bank_id=1 AND status='completed'),(SELECT jsonb_agg(id ORDER BY created_at DESC,id DESC) FROM (SELECT id,created_at FROM ops WHERE bank_id=1 AND status='completed' ORDER BY created_at DESC,id DESC LIMIT 100) p))$$,
 $$SELECT jsonb_build_array(max(c.total),jsonb_agg(p.id ORDER BY p.created_at DESC,p.id DESC) FILTER(WHERE p.id IS NOT NULL)) FROM (SELECT count(*) total FROM ops WHERE bank_id=1 AND status='completed') c LEFT JOIN (SELECT id,created_at FROM ops WHERE bank_id=1 AND status='completed' ORDER BY created_at DESC,id DESC LIMIT 100)p ON true$$,11);
SELECT * FROM pg_temp.compare('13 webhook count/page (server work)',
 $$SELECT jsonb_build_array((SELECT count(*) FROM hooks WHERE bank_id=1),(SELECT jsonb_agg(id ORDER BY created_at,id) FROM (SELECT id,created_at FROM hooks WHERE bank_id=1 ORDER BY created_at,id LIMIT 100) p))$$,
 $$SELECT jsonb_build_array(max(c.total),jsonb_agg(p.id ORDER BY p.created_at,p.id) FILTER(WHERE p.id IS NOT NULL)) FROM (SELECT count(*) total FROM hooks WHERE bank_id=1)c LEFT JOIN (SELECT id,created_at FROM hooks WHERE bank_id=1 ORDER BY created_at,id LIMIT 100)p ON true$$,11);
SELECT * FROM pg_temp.compare('13 child projection',
 $$SELECT jsonb_agg(jsonb_build_array(p.id,p.status,p.metadata->'sub_batch_index',p.metadata->'items_count') ORDER BY p.created_at,p.id) FROM (SELECT id,created_at,status,metadata,payload FROM ops WHERE bank_id=1 AND metadata @> '{"parent":1}' ORDER BY created_at,id LIMIT 10000) p$$,
 $$SELECT jsonb_agg(jsonb_build_array(id,status,metadata->'sub_batch_index',metadata->'items_count') ORDER BY created_at,id) FROM ops WHERE bank_id=1 AND metadata @> '{"parent":1}'$$,11);
CREATE FUNCTION pg_temp.writes(table_name text) RETURNS numeric LANGUAGE plpgsql AS $$
DECLARE start_time timestamptz; samples double precision[] := '{}'; i int;
BEGIN
  FOR i IN 1..7 LOOP
    start_time:=clock_timestamp();
    IF table_name='docs' THEN
      INSERT INTO docs SELECT id+1000000,bank_id,created_at,updated_at,content FROM docs WHERE id BETWEEN 1 AND 2000;
      UPDATE docs SET updated_at=updated_at+interval '1 day' WHERE id>1000000;
      DELETE FROM docs WHERE id>1000000;
    ELSE
      INSERT INTO ops SELECT id+1000000,bank_id,created_at,status,kind,payload,metadata FROM ops WHERE id BETWEEN 1 AND 2000;
      UPDATE ops SET status='completed' WHERE id>1000000;
      DELETE FROM ops WHERE id>1000000;
    END IF;
    samples:=array_append(samples,1000*extract(epoch FROM clock_timestamp()-start_time));
  END LOOP;
  RETURN round((SELECT percentile_cont(.5) WITHIN GROUP (ORDER BY x) FROM unnest(samples)x)::numeric,3);
END $$;
CREATE TEMP TABLE timings(label text, before_ms numeric);
INSERT INTO timings VALUES
 ('14 docs read',pg_temp.measure($$SELECT jsonb_agg(id ORDER BY updated_at DESC,created_at DESC,id) FROM (SELECT id,updated_at,created_at FROM docs WHERE bank_id=1 ORDER BY updated_at DESC,created_at DESC,id LIMIT 100) p$$,11)),
 ('14 deliveries read',pg_temp.measure($$SELECT jsonb_agg(id ORDER BY created_at DESC,id DESC) FROM (SELECT id,created_at FROM ops WHERE bank_id=0 AND kind='webhook_delivery' AND payload->>'webhook_id'='5' ORDER BY created_at DESC,id DESC LIMIT 100) p$$,11)),
 ('14 docs writes',pg_temp.writes('docs')), ('14 ops writes',pg_temp.writes('ops'));
CREATE INDEX docs_http_order ON docs(bank_id,updated_at DESC,created_at DESC,id);
CREATE INDEX ops_http_delivery ON ops(bank_id,(payload->>'webhook_id'),created_at DESC,id DESC) WHERE kind='webhook_delivery';
ANALYZE docs; ANALYZE ops;
SELECT label,before_ms,CASE label
 WHEN '14 docs read' THEN pg_temp.measure($$SELECT jsonb_agg(id ORDER BY updated_at DESC,created_at DESC,id) FROM (SELECT id,updated_at,created_at FROM docs WHERE bank_id=1 ORDER BY updated_at DESC,created_at DESC,id LIMIT 100) p$$,11)
 WHEN '14 deliveries read' THEN pg_temp.measure($$SELECT jsonb_agg(id ORDER BY created_at DESC,id DESC) FROM (SELECT id,created_at FROM ops WHERE bank_id=0 AND kind='webhook_delivery' AND payload->>'webhook_id'='5' ORDER BY created_at DESC,id DESC LIMIT 100) p$$,11)
 WHEN '14 docs writes' THEN pg_temp.writes('docs')
 ELSE pg_temp.writes('ops') END AS after_ms FROM timings;
SELECT pg_size_pretty(pg_relation_size('docs_http_order')) AS document_index,pg_size_pretty(pg_relation_size('ops_http_delivery')) AS delivery_index;
SELECT * FROM pg_temp.compare('11 indexed document offset',
 $$WITH p AS (SELECT id,row_number() OVER(ORDER BY updated_at DESC,created_at DESC,id) pos FROM docs WHERE bank_id=1 ORDER BY pos LIMIT 100 OFFSET 2000) SELECT jsonb_agg(id ORDER BY pos) FROM p$$,
 $$WITH p AS (SELECT id,updated_at,created_at FROM docs WHERE bank_id=1 ORDER BY updated_at DESC,created_at DESC,id LIMIT 100 OFFSET 2000) SELECT jsonb_agg(id ORDER BY updated_at DESC,created_at DESC,id) FROM p$$,11);
-- Paired write comparison on equal-size fresh tables, alternating trial order.
CREATE TEMP TABLE docs_plain (LIKE docs INCLUDING DEFAULTS);
INSERT INTO docs_plain SELECT * FROM docs;
ALTER TABLE docs_plain ADD PRIMARY KEY(id);
CREATE INDEX ON docs_plain(bank_id);
CREATE TEMP TABLE docs_indexed (LIKE docs_plain INCLUDING ALL);
INSERT INTO docs_indexed SELECT * FROM docs_plain;
CREATE INDEX ON docs_indexed(bank_id,updated_at DESC,created_at DESC,id);
CREATE TEMP TABLE ops_plain (LIKE ops INCLUDING DEFAULTS);
INSERT INTO ops_plain SELECT * FROM ops;
ALTER TABLE ops_plain ADD PRIMARY KEY(id);
CREATE INDEX ON ops_plain(bank_id,created_at DESC);
CREATE INDEX ON ops_plain(bank_id,status);
CREATE INDEX ON ops_plain USING gin(metadata);
CREATE TEMP TABLE ops_indexed (LIKE ops_plain INCLUDING ALL);
INSERT INTO ops_indexed SELECT * FROM ops_plain;
CREATE INDEX ON ops_indexed(bank_id,(payload->>'webhook_id'),created_at DESC,id DESC) WHERE kind='webhook_delivery';
ANALYZE docs_plain; ANALYZE docs_indexed; ANALYZE ops_plain; ANALYZE ops_indexed;
CREATE FUNCTION pg_temp.write_trial(target regclass, document boolean) RETURNS double precision LANGUAGE plpgsql AS $$
DECLARE start_time timestamptz:=clock_timestamp();
BEGIN
 IF document THEN
  EXECUTE format('INSERT INTO %s SELECT id+1000000,bank_id,created_at,updated_at,content FROM %s WHERE id BETWEEN 1 AND 2000',target,target);
  EXECUTE format('UPDATE %s SET updated_at=updated_at+interval ''1 day'' WHERE id>1000000',target);
 ELSE
  EXECUTE format('INSERT INTO %s SELECT id+1000000,bank_id,created_at,status,kind,payload,metadata FROM %s WHERE id BETWEEN 1 AND 2000',target,target);
  EXECUTE format('UPDATE %s SET status=''completed'' WHERE id>1000000',target);
 END IF;
 EXECUTE format('DELETE FROM %s WHERE id>1000000',target);
 RETURN 1000*extract(epoch FROM clock_timestamp()-start_time);
END $$;
CREATE TEMP TABLE paired_write(category text, baseline_ms double precision, indexed_ms double precision);
DO $$
DECLARE i int; plain double precision; indexed double precision; category text; document boolean;
BEGIN
 FOREACH category IN ARRAY ARRAY['docs','ops'] LOOP
  document:=category='docs';
  FOR i IN 1..13 LOOP
   IF i%2=0 THEN
    plain:=pg_temp.write_trial((category||'_plain')::regclass,document);
    indexed:=pg_temp.write_trial((category||'_indexed')::regclass,document);
   ELSE
    indexed:=pg_temp.write_trial((category||'_indexed')::regclass,document);
    plain:=pg_temp.write_trial((category||'_plain')::regclass,document);
   END IF;
   IF i>2 THEN INSERT INTO paired_write VALUES(category,plain,indexed); END IF;
  END LOOP;
 END LOOP;
END $$;
SELECT category,round(percentile_cont(.5) WITHIN GROUP (ORDER BY baseline_ms)::numeric,3) baseline_ms,
 round(percentile_cont(.5) WITHIN GROUP (ORDER BY indexed_ms)::numeric,3) indexed_ms,
 round((100*(percentile_cont(.5) WITHIN GROUP (ORDER BY indexed_ms/baseline_ms)-1))::numeric,1) median_overhead_pct
 FROM paired_write GROUP BY category ORDER BY category;
