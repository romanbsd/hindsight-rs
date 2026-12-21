\set ON_ERROR_STOP on
\timing on
SET jit=off;
SET statement_timeout=0;
SET work_mem='32MB';
CREATE EXTENSION IF NOT EXISTS vector;

-- Independent temporary fixtures. Each candidate is checked for identical
-- result rows before alternating execution plans are timed.
CREATE TEMP TABLE measurements(label text, variant text, planning double precision, execution double precision, blocks bigint);
CREATE FUNCTION pg_temp.paired(label text, baseline text, candidate text, repetitions int DEFAULT 5) RETURNS void LANGUAGE plpgsql AS $$
DECLARE equal boolean; trial int; alternative boolean; statement text; plan jsonb; root jsonb;
BEGIN
    EXECUTE format('SELECT NOT EXISTS(((%s) EXCEPT ALL (%s)) UNION ALL ((%s) EXCEPT ALL (%s)))',baseline,candidate,candidate,baseline) INTO equal;
    IF NOT equal THEN RAISE EXCEPTION 'result parity failed for %',label; END IF;
    FOR trial IN 0..repetitions LOOP
        FOREACH alternative IN ARRAY CASE WHEN trial % 2 = 0 THEN ARRAY[false,true] ELSE ARRAY[true,false] END LOOP
            statement := CASE WHEN alternative THEN candidate ELSE baseline END;
            EXECUTE 'EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) ' || statement INTO plan;
            root := plan->0->'Plan';
            IF trial>0 THEN
                INSERT INTO measurements VALUES(label, CASE WHEN alternative THEN 'candidate' ELSE 'baseline' END,
                    (plan->0->>'Planning Time')::float8,(plan->0->>'Execution Time')::float8,
                    coalesce((root->>'Local Hit Blocks')::bigint,0)+coalesce((root->>'Local Read Blocks')::bigint,0)+coalesce((root->>'Shared Hit Blocks')::bigint,0)+coalesce((root->>'Shared Read Blocks')::bigint,0));
            END IF;
        END LOOP;
    END LOOP;
END $$;

-- One 100,000-fact bank in a shared table containing another 900,000 facts.
CREATE TEMP TABLE review_memories AS
SELECT n AS id, (n-1)/100000 AS bank_id, (ARRAY['world','experience','observation'])[1+n%3] AS fact_type,
       to_tsvector('english','Notebook '||n||' '||(ARRAY['compiler','travel','garden','music','research','database','project','family','book','health','training','weather','meeting','finance','cooking','hiking'])[1+n%16]) AS search_vector,
       CASE WHEN n%11<>0 THEN timestamptz '2025-01-01'+(n*37%525600)*interval '1 minute' END AS occurred_start,
       CASE WHEN n%13<>0 THEN timestamptz '2025-01-01'+(n*37%525600)*interval '1 minute'+interval '2 hours' END AS occurred_end,
       timestamptz '2025-01-01'+(n*43%525600)*interval '1 minute' AS mentioned_at,
       (ARRAY[(n%13+1)::real,(n%17+1)::real]||array_fill(0.1::real,ARRAY[382]))::vector(384) AS embedding
FROM generate_series(1,1000000)n;
CREATE INDEX ON review_memories(bank_id,fact_type);
CREATE INDEX ON review_memories USING gin(search_vector);
CREATE INDEX ON review_memories(bank_id,fact_type,occurred_start);
CREATE INDEX ON review_memories(bank_id,fact_type,occurred_end);
CREATE INDEX ON review_memories(bank_id,fact_type,mentioned_at);
ANALYZE review_memories;

DO $$
DECLARE word text; baseline text; candidate text; query text; day_count int;
DECLARE start_at text := 'timestamptz ''2025-03-01'''; end_at text;
DECLARE predicates text[]; predicate text; prior text; arm text;
BEGIN
    FOREACH word IN ARRAY ARRAY['compiler','notebook'] LOOP
        query := format('plainto_tsquery(''english'',%L)',word);
        SELECT string_agg(format('(SELECT id,fact_type,ts_rank_cd(search_vector,%1$s)::float8 AS score FROM review_memories WHERE bank_id=0 AND fact_type=%2$L AND search_vector@@%1$s AND ts_rank_cd(search_vector,%1$s)>=0 ORDER BY score DESC,id LIMIT 100)',query,fact),' UNION ALL ') INTO baseline FROM unnest(ARRAY['world','experience','observation']) fact;
        baseline := 'SELECT * FROM ('||baseline||') q';
        candidate := format('WITH ranked AS MATERIALIZED (SELECT id,fact_type,ts_rank_cd(search_vector,%1$s)::float8 AS score FROM review_memories WHERE bank_id=0 AND search_vector@@%1$s) SELECT id,fact_type,score FROM (SELECT *,row_number() OVER(PARTITION BY fact_type ORDER BY score DESC,id) AS pos FROM ranked WHERE score>=0) q WHERE pos<=100',query);
        PERFORM pg_temp.paired('lexical-'||word,baseline,candidate);
    END LOOP;
    FOREACH day_count IN ARRAY ARRAY[1,30] LOOP
        end_at := start_at||format('+interval ''%s days''',day_count);
        predicates := ARRAY[format('(occurred_start<=%s AND occurred_end>=%s)',end_at,start_at),format('occurred_start BETWEEN %s AND %s',start_at,end_at),format('occurred_end BETWEEN %s AND %s',start_at,end_at),format('mentioned_at BETWEEN %s AND %s',start_at,end_at)];
        baseline := 'SELECT id FROM review_memories WHERE bank_id=0 AND fact_type=''world'' AND ('||array_to_string(predicates,' OR ')||')';
        prior := '';
        candidate := '';
        FOREACH predicate IN ARRAY predicates LOOP
            arm := 'SELECT id FROM review_memories WHERE bank_id=0 AND fact_type=''world'' AND ('||predicate||')'||CASE WHEN prior='' THEN '' ELSE ' AND ('||prior||') IS NOT TRUE' END;
            candidate := candidate||CASE WHEN candidate='' THEN '' ELSE ' UNION ALL ' END||arm;
            prior := prior||CASE WHEN prior='' THEN '' ELSE ' OR ' END||'('||predicate||')';
        END LOOP;
        PERFORM pg_temp.paired('temporal-overlap-'||day_count,baseline,'SELECT id FROM ('||candidate||') q');
    END LOOP;
    PERFORM pg_temp.paired('hnsw-eligibility',
        'SELECT (SELECT count(*) FROM (SELECT 1 FROM review_memories WHERE bank_id=0 AND fact_type=''world'' AND embedding IS NOT NULL LIMIT 10000) q)>=10000',
        'SELECT EXISTS(SELECT 1 FROM review_memories WHERE bank_id=0 AND fact_type=''world'' AND embedding IS NOT NULL OFFSET 9999 LIMIT 1)');
END $$;

-- The exact role-scoring projection used by knowledge search. Candidate
-- computes numeric role aggregates before producing JSON for the final hits.
CREATE TEMP TABLE review_passages AS
SELECT n AS idx, (n-1)/20 AS document_id,
       (ARRAY[(n%13+1)::real,(n%17+1)::real]||array_fill(0.1::real,ARRAY[382]))::vector(384) AS embedding
FROM generate_series(1,1000000)n;
CREATE INDEX ON review_passages(idx);
CREATE TEMP TABLE review_roles AS
SELECT n AS idx,(n-1)/20 AS document_id,(ARRAY['band','unit','page_text','sentence','window'])[1+n%5] AS role,
       (ARRAY[(n%11+1)::real,(n%19+1)::real]||array_fill(0.1::real,ARRAY[382]))::vector(384) AS embedding
FROM generate_series(1,1000000)n;
CREATE INDEX ON review_roles(idx,document_id);
ANALYZE review_passages;
ANALYZE review_roles;

DO $$
DECLARE size int; prefix text; baseline text; candidate text;
DECLARE vector text := '(ARRAY[2.0::real,4.0::real]||array_fill(0.1::real,ARRAY[382]))::vector(384)';
BEGIN
    FOREACH size IN ARRAY ARRAY[10000,100000,1000000] LOOP
        prefix := format('WITH scoped AS MATERIALIZED (SELECT document_id,idx,1-(embedding<=>%1$s) AS primary_score FROM review_passages WHERE idx<=%2$s), role_best AS (SELECT v.document_id,v.idx,v.role,max(1-(v.embedding<=>%1$s)) AS value FROM review_roles v JOIN scoped p USING(document_id,idx) GROUP BY v.document_id,v.idx,v.role), ',vector,size);
        baseline := prefix||'roles AS (SELECT document_id,idx,jsonb_object_agg(role,value) scores FROM role_best GROUP BY document_id,idx), base AS (SELECT p.*,coalesce(r.scores,''{}''::jsonb) scores FROM scoped p LEFT JOIN roles r USING(document_id,idx)), sides AS (SELECT *,CASE WHEN scores?''band'' THEN (primary_score+(scores->>''band'')::float8)/2 ELSE primary_score END image_score,greatest((scores->>''unit'')::float8,(scores->>''page_text'')::float8,(scores->>''sentence'')::float8) text_score FROM base), scored AS (SELECT *,CASE WHEN scores?''window'' THEN greatest(primary_score,(scores->>''window'')::float8) WHEN text_score IS NULL THEN image_score ELSE .5*image_score+.5*text_score END vector_score FROM sides), ranked AS (SELECT document_id,idx,scores,vector_score,(vector_score+max(vector_score) OVER(PARTITION BY document_id))/2 document_score FROM scored) SELECT * FROM (SELECT * FROM ranked ORDER BY document_score DESC,document_id,idx LIMIT 100) q';
        candidate := prefix||'roles AS (SELECT document_id,idx,max(value) FILTER(WHERE role=''band'') band,max(value) FILTER(WHERE role IN (''unit'',''page_text'',''sentence'')) text_score,max(value) FILTER(WHERE role=''window'') window_score FROM role_best GROUP BY document_id,idx), base AS (SELECT p.*,r.band,r.text_score,r.window_score,CASE WHEN r.band IS NOT NULL THEN (primary_score+r.band)/2 ELSE primary_score END image_score FROM scoped p LEFT JOIN roles r USING(document_id,idx)), scored AS (SELECT *,CASE WHEN window_score IS NOT NULL THEN greatest(primary_score,window_score) WHEN text_score IS NULL THEN image_score ELSE .5*image_score+.5*text_score END vector_score FROM base), ranked AS (SELECT document_id,idx,vector_score,(vector_score+max(vector_score) OVER(PARTITION BY document_id))/2 document_score FROM scored), top AS (SELECT * FROM ranked ORDER BY document_score DESC,document_id,idx LIMIT 100), top_roles AS (SELECT r.document_id,r.idx,jsonb_object_agg(r.role,r.value) scores FROM role_best r JOIN top t USING(document_id,idx) GROUP BY r.document_id,r.idx) SELECT top.document_id,top.idx,coalesce(top_roles.scores,''{}''::jsonb),top.vector_score,top.document_score FROM top LEFT JOIN top_roles USING(document_id,idx)';
        PERFORM pg_temp.paired('knowledge-roles-'||size,baseline,candidate,3);
    END LOOP;
END $$;

SELECT label, variant, round(percentile_cont(0.5) WITHIN GROUP(ORDER BY planning)::numeric,3) AS planning_ms,
       round(percentile_cont(0.5) WITHIN GROUP(ORDER BY execution)::numeric,3) AS execution_ms,
       percentile_cont(0.5) WITHIN GROUP(ORDER BY blocks)::bigint AS blocks
FROM measurements GROUP BY label,variant ORDER BY label,variant DESC;
