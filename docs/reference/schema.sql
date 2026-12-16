--
-- PostgreSQL database dump
--

\restrict 2ZQ1ugHSHxy0ZrtnoKkrkzwRwx7pq1eLWBr543a5oHE8wAr2ahvpCvGn8yHn22V

-- Dumped from database version 18.7 (Homebrew)
-- Dumped by pg_dump version 18.7 (Homebrew)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET transaction_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

--
-- Name: btree_gin; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS btree_gin WITH SCHEMA public;


--
-- Name: EXTENSION btree_gin; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION btree_gin IS 'support for indexing common datatypes in GIN';


--
-- Name: pg_trgm; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public;


--
-- Name: EXTENSION pg_trgm; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION pg_trgm IS 'text similarity measurement and index searching based on trigrams';


--
-- Name: vector; Type: EXTENSION; Schema: -; Owner: -
--

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;


--
-- Name: EXTENSION vector; Type: COMMENT; Schema: -; Owner: -
--

COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';


--
-- Name: banks_needing_consolidation(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.banks_needing_consolidation() RETURNS TABLE(schema_name text, bank_id text)
    LANGUAGE plpgsql STABLE
    AS $_$
        DECLARE
            sch text;
            prev_lock_timeout text;
        BEGIN
            prev_lock_timeout := current_setting('lock_timeout');
            PERFORM set_config('lock_timeout', '250ms', true);
            FOR sch IN
                SELECT n.nspname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = 'memory_units' AND c.relkind = 'r'
            LOOP
                BEGIN
                    RETURN QUERY EXECUTE format($q$
                        SELECT %1$L::text, b.bank_id
                        FROM %1$I.banks b
                        WHERE COALESCE(b.config -> 'enable_auto_consolidation', 'true'::jsonb) <> 'false'::jsonb
                          AND NOT EXISTS (
                              SELECT 1 FROM %1$I.async_operations o
                              WHERE o.bank_id = b.bank_id
                                AND o.operation_type = 'consolidation'
                                AND o.status IN ('pending', 'processing')
                          )
                          AND EXISTS (
                              SELECT 1 FROM %1$I.memory_units m
                              WHERE m.bank_id = b.bank_id
                                AND m.consolidated_at IS NULL
                                AND m.fact_type IN ('experience', 'world')
                          )
                          AND (
                              EXISTS (
                                  SELECT 1 FROM (
                                      SELECT m.consolidation_failed_at
                                      FROM %1$I.memory_units m
                                      WHERE m.bank_id = b.bank_id
                                        AND m.consolidated_at IS NULL
                                        AND m.fact_type IN ('experience', 'world')
                                      ORDER BY m.created_at DESC
                                      LIMIT 100
                                  ) newest
                                  WHERE newest.consolidation_failed_at IS NULL
                              )
                              OR (
                                  SELECT count(*) FROM %1$I.memory_units m
                                  WHERE m.bank_id = b.bank_id
                                    AND m.consolidated_at IS NULL
                                    AND m.fact_type IN ('experience', 'world')
                              ) > (
                                  SELECT count(*) FROM %1$I.memory_units f
                                  WHERE f.bank_id = b.bank_id
                                    AND f.consolidation_failed_at IS NOT NULL
                                    AND f.fact_type IN ('experience', 'world')
                              )
                          )
                    $q$, sch);

                EXCEPTION
                    -- Schema or its tables vanished between the pg_class
                    -- snapshot and this query (tenant dropped or migrating).
                    WHEN undefined_table OR invalid_schema_name OR undefined_column THEN
                        CONTINUE;
                    -- Schema is mid-DDL and holds (or has queued) an
                    -- AccessExclusiveLock. Skip it rather than wait: waiting is
                    -- what closes the deadlock cycle. deadlock_detected is
                    -- belt-and-braces for a cycle formed before lock_timeout.
                    WHEN lock_not_available OR deadlock_detected THEN
                        CONTINUE;
                END;
            END LOOP;
            PERFORM set_config('lock_timeout', prev_lock_timeout, true);
        END;
        $_$;


--
-- Name: banks_with_attachments_in_window(timestamp with time zone, timestamp with time zone); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.banks_with_attachments_in_window(p_after timestamp with time zone, p_before timestamp with time zone) RETURNS TABLE(schema_name text, bank_id text)
    LANGUAGE plpgsql STABLE
    AS $_$
        DECLARE
            sch text;
            prev_lock_timeout text;
        BEGIN
            prev_lock_timeout := current_setting('lock_timeout');
            PERFORM set_config('lock_timeout', '250ms', true);
            FOR sch IN
                SELECT n.nspname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = 'attachments' AND c.relkind = 'r'
                  -- A table that never held a row has no pages: skip it unopened.
                  AND pg_relation_size(c.oid) > 0
            LOOP
                BEGIN
                    RETURN QUERY EXECUTE format($q$
                        SELECT DISTINCT %1$L::text, a.bank_id
                        FROM %1$I.attachments a
                        WHERE a.created_at >= $1 AND a.created_at < $2
                    $q$, sch) USING p_after, p_before;
                EXCEPTION
                    -- Schema or its table vanished between the pg_class
                    -- snapshot and this query (tenant dropped or migrating).
                    WHEN undefined_table OR invalid_schema_name OR undefined_column THEN
                        CONTINUE;
                    -- Schema is mid-DDL: skip it rather than wait (c8b4e2a71f95).
                    WHEN lock_not_available OR deadlock_detected THEN
                        CONTINUE;
                END;
            END LOOP;
            PERFORM set_config('lock_timeout', prev_lock_timeout, true);
        END;
        $_$;


--
-- Name: mental_models_with_cron(); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.mental_models_with_cron() RETURNS TABLE(schema_name text, bank_id text, mental_model_id text, refresh_cron text, last_refreshed_at timestamp with time zone, full_refresh_cron text, last_full_refreshed_at timestamp with time zone)
    LANGUAGE plpgsql STABLE
    AS $_$
        DECLARE
            sch text;
            prev_lock_timeout text;
        BEGIN
            prev_lock_timeout := current_setting('lock_timeout');
            PERFORM set_config('lock_timeout', '250ms', true);
            FOR sch IN
                SELECT n.nspname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = 'mental_models' AND c.relkind = 'r'
            LOOP
                BEGIN
                    RETURN QUERY EXECUTE format($q$
                        SELECT %1$L::text, mm.bank_id::text, mm.id::text,
                               mm.trigger->>'refresh_cron', mm.last_refreshed_at,
                               mm.trigger->>'full_refresh_cron', mm.last_full_refreshed_at
                        FROM %1$I.mental_models mm
                        WHERE (COALESCE(mm.trigger->>'refresh_cron', '') <> ''
                               OR COALESCE(mm.trigger->>'full_refresh_cron', '') <> '')
                          AND NOT EXISTS (
                              SELECT 1 FROM %1$I.async_operations o
                              WHERE o.bank_id = mm.bank_id
                                AND o.operation_type = 'refresh_mental_model'
                                AND o.status IN ('pending', 'processing')
                                AND o.task_payload->>'mental_model_id' = mm.id::text
                          )
                    $q$, sch);

                EXCEPTION
                    WHEN undefined_table OR invalid_schema_name OR undefined_column THEN
                        CONTINUE;
                    WHEN lock_not_available OR deadlock_detected THEN
                        CONTINUE;
                END;
            END LOOP;
            PERFORM set_config('lock_timeout', prev_lock_timeout, true);
        END;
        $_$;


--
-- Name: schemas_with_expired_operations(integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.schemas_with_expired_operations(p_days integer) RETURNS SETOF text
    LANGUAGE plpgsql STABLE
    AS $_$
        DECLARE
            sch text;
            has_expired boolean;
            prev_lock_timeout text;
        BEGIN
            -- Zero (or negative) retention means "keep forever": report nothing
            -- so the caller skips the sweep entirely.
            IF p_days IS NULL OR p_days <= 0 THEN
                RETURN;
            END IF;
            prev_lock_timeout := current_setting('lock_timeout');
            PERFORM set_config('lock_timeout', '250ms', true);
            FOR sch IN
                SELECT n.nspname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = 'async_operations' AND c.relkind = 'r'
            LOOP
                BEGIN
                    -- Matches the worker's prune predicate: only terminal rows
                    -- are eligible, so a schema holding nothing but pending or
                    -- processing work is correctly reported as having nothing
                    -- to prune. Uses idx_async_operations_terminal_cleanup.
                    EXECUTE format(
                        'SELECT EXISTS ('
                        '  SELECT 1 FROM %I.async_operations'
                        '  WHERE status IN (''completed'', ''failed'', ''cancelled'')'
                        '    AND updated_at < NOW() - make_interval(days => $1)'
                        ')',
                        sch
                    ) INTO has_expired USING p_days;

                EXCEPTION
                    -- Schema or its tables vanished between the pg_class
                    -- snapshot and this query (tenant dropped or migrating).
                    WHEN undefined_table OR invalid_schema_name OR undefined_column THEN
                        CONTINUE;
                    -- Schema is mid-DDL and holds (or has queued) an
                    -- AccessExclusiveLock. Skip it rather than wait: waiting is
                    -- what closes the deadlock cycle. deadlock_detected is
                    -- belt-and-braces for a cycle formed before lock_timeout.
                    WHEN lock_not_available OR deadlock_detected THEN
                        CONTINUE;
                END;
                IF has_expired THEN
                    RETURN NEXT sch;
                END IF;
            END LOOP;
            PERFORM set_config('lock_timeout', prev_lock_timeout, true);
        END;
        $_$;


--
-- Name: schemas_with_expired_rows(text, text, integer); Type: FUNCTION; Schema: public; Owner: -
--

CREATE FUNCTION public.schemas_with_expired_rows(p_table text, p_ts_col text, p_days integer) RETURNS SETOF text
    LANGUAGE plpgsql STABLE
    AS $_$
        DECLARE
            sch text;
            has_expired boolean;
            prev_lock_timeout text;
        BEGIN
            IF p_days IS NULL OR p_days <= 0 THEN
                RETURN;
            END IF;
            prev_lock_timeout := current_setting('lock_timeout');
            PERFORM set_config('lock_timeout', '250ms', true);
            FOR sch IN
                SELECT n.nspname
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = p_table AND c.relkind = 'r'
            LOOP
                BEGIN
                    EXECUTE format(
                        'SELECT EXISTS (SELECT 1 FROM %I.%I WHERE %I < NOW() - make_interval(days => $1))',
                        sch, p_table, p_ts_col
                    ) INTO has_expired USING p_days;

                EXCEPTION
                    -- Schema or its tables vanished between the pg_class
                    -- snapshot and this query (tenant dropped or migrating).
                    WHEN undefined_table OR invalid_schema_name OR undefined_column THEN
                        CONTINUE;
                    -- Schema is mid-DDL and holds (or has queued) an
                    -- AccessExclusiveLock. Skip it rather than wait: waiting is
                    -- what closes the deadlock cycle. deadlock_detected is
                    -- belt-and-braces for a cycle formed before lock_timeout.
                    WHEN lock_not_available OR deadlock_detected THEN
                        CONTINUE;
                END;
                IF has_expired THEN
                    RETURN NEXT sch;
                END IF;
            END LOOP;
            PERFORM set_config('lock_timeout', prev_lock_timeout, true);
        END;
        $_$;


SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: alembic_version; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.alembic_version (
    version_num character varying(32) NOT NULL
);


--
-- Name: async_operations; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.async_operations (
    operation_id uuid DEFAULT gen_random_uuid() NOT NULL,
    bank_id text NOT NULL,
    operation_type text NOT NULL,
    status text DEFAULT 'pending'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    completed_at timestamp with time zone,
    error_message text,
    result_metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    worker_id text,
    claimed_at timestamp with time zone,
    retry_count integer DEFAULT 0 NOT NULL,
    task_payload jsonb,
    next_retry_at timestamp with time zone,
    serialization_key text,
    CONSTRAINT async_operations_status_check CHECK ((status = ANY (ARRAY['pending'::text, 'processing'::text, 'completed'::text, 'failed'::text, 'cancelled'::text])))
);


--
-- Name: attachments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.attachments (
    bank_id text NOT NULL,
    attachment_hash character varying(64) NOT NULL,
    short_id character varying(12) NOT NULL,
    media_type text NOT NULL,
    byte_size bigint NOT NULL,
    storage_key text NOT NULL,
    kind text DEFAULT 'image'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    document_id text NOT NULL,
    filename text
);


--
-- Name: audit_log; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.audit_log (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    action text NOT NULL,
    transport text NOT NULL,
    bank_id text,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    ended_at timestamp with time zone,
    request jsonb,
    response jsonb,
    metadata jsonb DEFAULT '{}'::jsonb
);


--
-- Name: bank_aliases; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.bank_aliases (
    alias text NOT NULL,
    bank_id text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    is_primary boolean DEFAULT false NOT NULL
);


--
-- Name: bank_stats_cache; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.bank_stats_cache (
    bank_id text NOT NULL,
    payload jsonb NOT NULL,
    computed_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: banks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.banks (
    bank_id text NOT NULL,
    name text,
    disposition jsonb DEFAULT '{"empathy": 3, "literalism": 3, "skepticism": 3}'::jsonb CONSTRAINT banks_personality_not_null NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    mission text,
    last_consolidated_at timestamp with time zone,
    mission_changed_at timestamp with time zone,
    config jsonb DEFAULT '{}'::jsonb NOT NULL,
    internal_id uuid DEFAULT gen_random_uuid() NOT NULL,
    kind text DEFAULT 'memory'::text NOT NULL
);


--
-- Name: chunks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.chunks (
    chunk_id text NOT NULL,
    document_id text NOT NULL,
    bank_id text NOT NULL,
    chunk_index integer NOT NULL,
    chunk_text text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    content_hash text
);


--
-- Name: directives; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.directives (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    bank_id text NOT NULL,
    name character varying(256) NOT NULL,
    content text NOT NULL,
    priority integer DEFAULT 0 NOT NULL,
    is_active boolean DEFAULT true NOT NULL,
    tags character varying[] DEFAULT ARRAY[]::character varying[],
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.documents (
    id text NOT NULL,
    bank_id text NOT NULL,
    original_text text,
    content_hash text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    retain_params jsonb,
    tags character varying[] DEFAULT '{}'::character varying[] NOT NULL,
    file_storage_key text,
    file_original_name text,
    file_content_type text
);


--
-- Name: entities; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entities (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    canonical_name text NOT NULL,
    bank_id text NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    first_seen timestamp with time zone DEFAULT now() NOT NULL,
    last_seen timestamp with time zone DEFAULT now() NOT NULL,
    mention_count integer DEFAULT 1 NOT NULL,
    entity_kind text DEFAULT 'regular'::text NOT NULL,
    CONSTRAINT chk_entities_entity_kind CHECK ((entity_kind = ANY (ARRAY['regular'::text, 'label'::text])))
);


--
-- Name: entity_cooccurrences; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entity_cooccurrences (
    entity_id_1 uuid NOT NULL,
    entity_id_2 uuid NOT NULL,
    cooccurrence_count integer DEFAULT 1 NOT NULL,
    last_cooccurred timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT entity_cooccurrence_order_check CHECK ((entity_id_1 < entity_id_2))
);


--
-- Name: entity_maintenance_queue; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.entity_maintenance_queue (
    bank_id text NOT NULL,
    entity_id uuid NOT NULL,
    enqueued_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: file_storage; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.file_storage (
    storage_key text NOT NULL,
    data bytea NOT NULL
);


--
-- Name: graph_maintenance_queue; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.graph_maintenance_queue (
    bank_id text NOT NULL,
    unit_id uuid NOT NULL,
    enqueued_at timestamp with time zone DEFAULT now() NOT NULL,
    claimed_at timestamp with time zone
);


--
-- Name: invalidated_memory_units; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.invalidated_memory_units (
    id uuid DEFAULT gen_random_uuid() CONSTRAINT memory_units_id_not_null NOT NULL,
    bank_id text CONSTRAINT memory_units_bank_id_not_null NOT NULL,
    document_id text,
    text text CONSTRAINT memory_units_text_not_null NOT NULL,
    context text,
    event_date timestamp with time zone,
    occurred_start timestamp with time zone,
    occurred_end timestamp with time zone,
    mentioned_at timestamp with time zone,
    fact_type text DEFAULT 'world'::text CONSTRAINT memory_units_fact_type_not_null NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb CONSTRAINT memory_units_metadata_not_null NOT NULL,
    created_at timestamp with time zone DEFAULT now() CONSTRAINT memory_units_created_at_not_null NOT NULL,
    updated_at timestamp with time zone DEFAULT now() CONSTRAINT memory_units_updated_at_not_null NOT NULL,
    chunk_id text,
    tags character varying[] DEFAULT '{}'::character varying[] CONSTRAINT memory_units_tags_not_null NOT NULL,
    proof_count integer DEFAULT 1,
    source_memory_ids uuid[] DEFAULT ARRAY[]::uuid[],
    consolidated_at timestamp with time zone,
    observation_scopes jsonb,
    text_signals text,
    consolidation_failed_at timestamp with time zone,
    edited_at timestamp with time zone,
    invalidation_reason text,
    invalidated_at timestamp with time zone DEFAULT now(),
    entity_ids uuid[],
    causal_links jsonb DEFAULT '[]'::jsonb NOT NULL,
    attachment_ids text[] DEFAULT '{}'::text[] NOT NULL,
    consolidation_outage_failures integer,
    consolidation_outage_at timestamp with time zone
);


--
-- Name: kb_documents; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.kb_documents (
    bank_id text NOT NULL,
    document_id text NOT NULL,
    filename text,
    content_type text NOT NULL,
    media_type text NOT NULL,
    size_bytes bigint DEFAULT 0 NOT NULL,
    storage_key text,
    content_hash text NOT NULL,
    status text DEFAULT 'pending'::text NOT NULL,
    error text,
    passage_count integer DEFAULT 0 NOT NULL,
    tags text[] DEFAULT '{}'::text[] NOT NULL,
    source_document_id text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    content_tokens bigint DEFAULT 0 NOT NULL
);


--
-- Name: kb_passage_vectors; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.kb_passage_vectors (
    bank_id text NOT NULL,
    document_id text NOT NULL,
    idx integer NOT NULL,
    role text NOT NULL,
    n integer NOT NULL,
    embedding public.vector NOT NULL
);


--
-- Name: kb_passages; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.kb_passages (
    bank_id text NOT NULL,
    document_id text NOT NULL,
    idx integer NOT NULL,
    modality text NOT NULL,
    text text,
    page integer,
    start_ms integer,
    end_ms integer,
    media_key text,
    embedding public.vector NOT NULL,
    search_vector tsvector
);


--
-- Name: kb_staged_passage_vectors; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.kb_staged_passage_vectors (
    bank_id text NOT NULL,
    document_id text NOT NULL,
    idx integer NOT NULL,
    role text NOT NULL,
    n integer NOT NULL,
    embedding public.vector NOT NULL
);


--
-- Name: kb_staged_passages; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.kb_staged_passages (
    bank_id text NOT NULL,
    document_id text NOT NULL,
    idx integer NOT NULL,
    modality text NOT NULL,
    text text,
    page integer,
    start_ms integer,
    end_ms integer,
    media_key text,
    embedding public.vector NOT NULL
);


--
-- Name: knowledge_pages; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.knowledge_pages (
    id character varying(64) NOT NULL,
    bank_id text NOT NULL,
    parent_id character varying(64),
    kind character varying(16) NOT NULL,
    name text NOT NULL,
    mental_model_id text,
    sort_order integer DEFAULT 0 NOT NULL,
    managed boolean DEFAULT false NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT ck_knowledge_pages_kind CHECK (((kind)::text = ANY ((ARRAY['folder'::character varying, 'page'::character varying])::text[])))
);


--
-- Name: llm_requests; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.llm_requests (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    bank_id text,
    operation text,
    scope text,
    trace_id text,
    span_id text,
    parent_span_id text,
    provider text,
    model text,
    status text NOT NULL,
    started_at timestamp with time zone DEFAULT now() NOT NULL,
    ended_at timestamp with time zone,
    duration_ms integer,
    input_tokens integer,
    output_tokens integer,
    cached_tokens integer,
    total_tokens integer,
    input jsonb,
    output jsonb,
    error text,
    llm_info jsonb DEFAULT '{}'::jsonb,
    metadata jsonb DEFAULT '{}'::jsonb,
    thoughts_tokens integer
);


--
-- Name: memory_links; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_links (
    from_unit_id uuid NOT NULL,
    to_unit_id uuid NOT NULL,
    link_type text NOT NULL,
    entity_id uuid,
    weight double precision DEFAULT '1'::double precision NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    bank_id text NOT NULL,
    CONSTRAINT memory_links_link_type_check CHECK ((link_type = ANY (ARRAY['temporal'::text, 'semantic'::text, 'entity'::text, 'causes'::text, 'caused_by'::text, 'enables'::text, 'prevents'::text]))),
    CONSTRAINT memory_links_weight_check CHECK (((weight >= (0.0)::double precision) AND (weight <= (1.0)::double precision)))
);


--
-- Name: memory_units; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.memory_units (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    bank_id text NOT NULL,
    document_id text,
    text text NOT NULL,
    embedding public.vector(384),
    context text,
    event_date timestamp with time zone,
    occurred_start timestamp with time zone,
    occurred_end timestamp with time zone,
    mentioned_at timestamp with time zone,
    fact_type text DEFAULT 'world'::text NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    chunk_id text,
    tags character varying[] DEFAULT '{}'::character varying[] NOT NULL,
    proof_count integer DEFAULT 1,
    source_memory_ids uuid[] DEFAULT ARRAY[]::uuid[],
    consolidated_at timestamp with time zone,
    observation_scopes jsonb,
    text_signals text,
    search_vector tsvector,
    consolidation_failed_at timestamp with time zone,
    edited_at timestamp with time zone,
    attachment_ids text[] DEFAULT '{}'::text[] NOT NULL,
    consolidation_outage_failures integer,
    consolidation_outage_at timestamp with time zone,
    CONSTRAINT memory_units_fact_type_check CHECK ((fact_type = ANY (ARRAY['world'::text, 'experience'::text, 'observation'::text])))
);


--
-- Name: mental_model_history; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.mental_model_history (
    id bigint NOT NULL,
    mental_model_id text NOT NULL,
    bank_id text NOT NULL,
    content jsonb NOT NULL,
    changed_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: mental_model_history_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.mental_model_history ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.mental_model_history_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: mental_models; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.mental_models (
    id text DEFAULT gen_random_uuid() CONSTRAINT pinned_reflections_id_not_null NOT NULL,
    bank_id text CONSTRAINT pinned_reflections_bank_id_not_null NOT NULL,
    name character varying(256) CONSTRAINT pinned_reflections_name_not_null NOT NULL,
    source_query text CONSTRAINT pinned_reflections_source_query_not_null NOT NULL,
    content text CONSTRAINT pinned_reflections_content_not_null NOT NULL,
    embedding public.vector(384),
    tags character varying[] DEFAULT ARRAY[]::character varying[],
    last_refreshed_at timestamp with time zone DEFAULT now() CONSTRAINT pinned_reflections_last_refreshed_at_not_null NOT NULL,
    created_at timestamp with time zone DEFAULT now() CONSTRAINT pinned_reflections_created_at_not_null NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, (((COALESCE(name, ''::character varying))::text || ' '::text) || content))) STORED,
    reflect_response jsonb,
    max_tokens integer DEFAULT 2048 NOT NULL,
    trigger jsonb DEFAULT '{"refresh_after_consolidation": false}'::jsonb NOT NULL,
    last_refreshed_source_query text,
    structured_content jsonb,
    subtype character varying(32) DEFAULT 'structural'::character varying NOT NULL,
    description text DEFAULT ''::text NOT NULL,
    entity_id uuid,
    observations jsonb DEFAULT '{"observations": []}'::jsonb,
    links character varying[],
    last_updated timestamp with time zone,
    last_memory_seen_at timestamp with time zone,
    last_refresh_failed_at timestamp with time zone,
    last_full_refreshed_at timestamp with time zone,
    CONSTRAINT ck_mental_models_subtype CHECK (((subtype)::text = ANY ((ARRAY['structural'::character varying, 'emergent'::character varying, 'pinned'::character varying, 'learned'::character varying])::text[])))
);


--
-- Name: observation_history; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.observation_history (
    id bigint NOT NULL,
    observation_id uuid NOT NULL,
    bank_id text NOT NULL,
    content jsonb NOT NULL,
    changed_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: observation_history_id_seq; Type: SEQUENCE; Schema: public; Owner: -
--

ALTER TABLE public.observation_history ALTER COLUMN id ADD GENERATED BY DEFAULT AS IDENTITY (
    SEQUENCE NAME public.observation_history_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1
);


--
-- Name: session_moments; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.session_moments (
    bank_id text NOT NULL,
    session_id text NOT NULL,
    seq bigint NOT NULL,
    at timestamp with time zone DEFAULT now() NOT NULL,
    thought_seq integer,
    thought_number integer,
    record jsonb NOT NULL,
    thought jsonb
);


--
-- Name: session_turns; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.session_turns (
    bank_id text NOT NULL,
    session_id text NOT NULL,
    seq bigint NOT NULL,
    role text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    text text,
    data jsonb DEFAULT '{}'::jsonb NOT NULL,
    search_vector tsvector,
    message_id text NOT NULL
);


--
-- Name: sessions; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.sessions (
    bank_id text NOT NULL,
    session_id text NOT NULL,
    document_id text NOT NULL,
    settings jsonb DEFAULT '{}'::jsonb NOT NULL,
    metadata jsonb DEFAULT '{}'::jsonb NOT NULL,
    watch_state jsonb DEFAULT '{}'::jsonb NOT NULL,
    request_file text,
    outcomes jsonb DEFAULT '{}'::jsonb NOT NULL,
    message_count integer DEFAULT 0 NOT NULL,
    last_seq bigint DEFAULT 0 NOT NULL,
    saved_seq bigint DEFAULT 0 NOT NULL,
    turns_since_save integer DEFAULT 0 NOT NULL,
    last_turn_end text,
    acked_thought integer DEFAULT 0 NOT NULL,
    last_thought_number integer DEFAULT 0 NOT NULL,
    thought_count integer DEFAULT 0 NOT NULL,
    verdicts jsonb DEFAULT '{}'::jsonb NOT NULL,
    checking_since timestamp with time zone,
    pending_since timestamp with time zone,
    last_event_at timestamp with time zone,
    save_plan jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL
);


--
-- Name: unit_entities; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.unit_entities (
    unit_id uuid NOT NULL,
    entity_id uuid NOT NULL
);


--
-- Name: webhooks; Type: TABLE; Schema: public; Owner: -
--

CREATE TABLE public.webhooks (
    id uuid DEFAULT gen_random_uuid() NOT NULL,
    bank_id text,
    url text NOT NULL,
    secret text,
    event_types text[] DEFAULT '{}'::text[] NOT NULL,
    enabled boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    updated_at timestamp with time zone DEFAULT now() NOT NULL,
    http_config jsonb DEFAULT '{}'::jsonb NOT NULL
);


--
-- Name: alembic_version alembic_version_pkc; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.alembic_version
    ADD CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num);


--
-- Name: audit_log audit_log_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.audit_log
    ADD CONSTRAINT audit_log_pkey PRIMARY KEY (id);


--
-- Name: bank_aliases bank_aliases_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bank_aliases
    ADD CONSTRAINT bank_aliases_pkey PRIMARY KEY (alias);


--
-- Name: bank_stats_cache bank_stats_cache_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bank_stats_cache
    ADD CONSTRAINT bank_stats_cache_pkey PRIMARY KEY (bank_id);


--
-- Name: banks banks_internal_id_unique; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.banks
    ADD CONSTRAINT banks_internal_id_unique UNIQUE (internal_id);


--
-- Name: directives directives_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.directives
    ADD CONSTRAINT directives_pkey PRIMARY KEY (id);


--
-- Name: entity_maintenance_queue entity_maintenance_queue_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_maintenance_queue
    ADD CONSTRAINT entity_maintenance_queue_pkey PRIMARY KEY (bank_id, entity_id);


--
-- Name: file_storage file_storage_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.file_storage
    ADD CONSTRAINT file_storage_pkey PRIMARY KEY (storage_key);


--
-- Name: graph_maintenance_queue graph_maintenance_queue_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.graph_maintenance_queue
    ADD CONSTRAINT graph_maintenance_queue_pkey PRIMARY KEY (bank_id, unit_id);


--
-- Name: kb_documents kb_documents_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_documents
    ADD CONSTRAINT kb_documents_pkey PRIMARY KEY (bank_id, document_id);


--
-- Name: kb_passage_vectors kb_passage_vectors_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_passage_vectors
    ADD CONSTRAINT kb_passage_vectors_pkey PRIMARY KEY (bank_id, document_id, idx, role, n);


--
-- Name: kb_passages kb_passages_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_passages
    ADD CONSTRAINT kb_passages_pkey PRIMARY KEY (bank_id, document_id, idx);


--
-- Name: kb_staged_passage_vectors kb_staged_passage_vectors_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_staged_passage_vectors
    ADD CONSTRAINT kb_staged_passage_vectors_pkey PRIMARY KEY (bank_id, document_id, idx, role, n);


--
-- Name: kb_staged_passages kb_staged_passages_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_staged_passages
    ADD CONSTRAINT kb_staged_passages_pkey PRIMARY KEY (bank_id, document_id, idx);


--
-- Name: llm_requests llm_requests_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.llm_requests
    ADD CONSTRAINT llm_requests_pkey PRIMARY KEY (id);


--
-- Name: mental_model_history mental_model_history_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.mental_model_history
    ADD CONSTRAINT mental_model_history_pkey PRIMARY KEY (id);


--
-- Name: mental_models mental_models_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.mental_models
    ADD CONSTRAINT mental_models_pkey PRIMARY KEY (bank_id, id);


--
-- Name: observation_history observation_history_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.observation_history
    ADD CONSTRAINT observation_history_pkey PRIMARY KEY (id);


--
-- Name: async_operations pk_async_operations; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.async_operations
    ADD CONSTRAINT pk_async_operations PRIMARY KEY (operation_id);


--
-- Name: attachments pk_attachments; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT pk_attachments PRIMARY KEY (bank_id, document_id, attachment_hash);


--
-- Name: banks pk_banks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.banks
    ADD CONSTRAINT pk_banks PRIMARY KEY (bank_id);


--
-- Name: chunks pk_chunks; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.chunks
    ADD CONSTRAINT pk_chunks PRIMARY KEY (chunk_id);


--
-- Name: documents pk_documents; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.documents
    ADD CONSTRAINT pk_documents PRIMARY KEY (id, bank_id);


--
-- Name: entities pk_entities; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entities
    ADD CONSTRAINT pk_entities PRIMARY KEY (id);


--
-- Name: entity_cooccurrences pk_entity_cooccurrences; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_cooccurrences
    ADD CONSTRAINT pk_entity_cooccurrences PRIMARY KEY (entity_id_1, entity_id_2);


--
-- Name: knowledge_pages pk_knowledge_pages; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.knowledge_pages
    ADD CONSTRAINT pk_knowledge_pages PRIMARY KEY (id);


--
-- Name: memory_units pk_memory_units; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_units
    ADD CONSTRAINT pk_memory_units PRIMARY KEY (id);


--
-- Name: unit_entities pk_unit_entities; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.unit_entities
    ADD CONSTRAINT pk_unit_entities PRIMARY KEY (unit_id, entity_id);


--
-- Name: session_moments session_moments_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.session_moments
    ADD CONSTRAINT session_moments_pkey PRIMARY KEY (bank_id, session_id, seq);


--
-- Name: session_turns session_turns_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.session_turns
    ADD CONSTRAINT session_turns_pkey PRIMARY KEY (bank_id, session_id, seq);


--
-- Name: sessions sessions_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sessions
    ADD CONSTRAINT sessions_pkey PRIMARY KEY (bank_id, session_id);


--
-- Name: webhooks webhooks_pkey; Type: CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.webhooks
    ADD CONSTRAINT webhooks_pkey PRIMARY KEY (id);


--
-- Name: entities_bank_lower_name_trgm_nonlabel_idx; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX entities_bank_lower_name_trgm_nonlabel_idx ON public.entities USING gin (bank_id, lower(canonical_name) public.gin_trgm_ops) WHERE (entity_kind <> 'label'::text);


--
-- Name: idx_async_operations_bank_created_desc; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_bank_created_desc ON public.async_operations USING btree (bank_id, created_at DESC);


--
-- Name: idx_async_operations_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_bank_id ON public.async_operations USING btree (bank_id);


--
-- Name: idx_async_operations_bank_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_bank_status ON public.async_operations USING btree (bank_id, status);


--
-- Name: idx_async_operations_pending_claim; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_pending_claim ON public.async_operations USING btree (status, created_at) WHERE ((status = 'pending'::text) AND (task_payload IS NOT NULL));


--
-- Name: idx_async_operations_result_metadata; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_result_metadata ON public.async_operations USING gin (result_metadata);


--
-- Name: idx_async_operations_serialization_key; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_serialization_key ON public.async_operations USING btree (bank_id, serialization_key) WHERE ((serialization_key IS NOT NULL) AND (status = ANY (ARRAY['pending'::text, 'processing'::text])));


--
-- Name: idx_async_operations_status; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_status ON public.async_operations USING btree (status);


--
-- Name: idx_async_operations_status_retry; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_status_retry ON public.async_operations USING btree (status, next_retry_at);


--
-- Name: idx_async_operations_terminal_cleanup; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_terminal_cleanup ON public.async_operations USING btree (updated_at, operation_id) WHERE (status = ANY (ARRAY['completed'::text, 'failed'::text, 'cancelled'::text]));


--
-- Name: idx_async_operations_worker_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_async_operations_worker_id ON public.async_operations USING btree (worker_id) WHERE (worker_id IS NOT NULL);


--
-- Name: idx_audit_log_action_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_audit_log_action_started ON public.audit_log USING btree (action, started_at DESC);


--
-- Name: idx_audit_log_bank_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_audit_log_bank_started ON public.audit_log USING btree (bank_id, started_at DESC);


--
-- Name: idx_audit_log_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_audit_log_started ON public.audit_log USING btree (started_at DESC);


--
-- Name: idx_bank_aliases_bank; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_bank_aliases_bank ON public.bank_aliases USING btree (bank_id);


--
-- Name: idx_bank_aliases_one_primary; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_bank_aliases_one_primary ON public.bank_aliases USING btree (bank_id) WHERE is_primary;


--
-- Name: idx_banks_config; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_banks_config ON public.banks USING gin (config);


--
-- Name: idx_chunks_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_chunks_bank_id ON public.chunks USING btree (bank_id);


--
-- Name: idx_chunks_document_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_chunks_document_id ON public.chunks USING btree (document_id);


--
-- Name: idx_directives_bank_active; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_directives_bank_active ON public.directives USING btree (bank_id, is_active);


--
-- Name: idx_directives_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_directives_bank_id ON public.directives USING btree (bank_id);


--
-- Name: idx_directives_tags; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_directives_tags ON public.directives USING gin (tags);


--
-- Name: idx_documents_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_documents_bank_id ON public.documents USING btree (bank_id);


--
-- Name: idx_entities_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_entities_bank_id ON public.entities USING btree (bank_id);


--
-- Name: idx_entities_bank_lower_name; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_entities_bank_lower_name ON public.entities USING btree (bank_id, lower(canonical_name));


--
-- Name: idx_entities_bank_name; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_entities_bank_name ON public.entities USING btree (bank_id, canonical_name);


--
-- Name: idx_entity_cooccurrences_count; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_entity_cooccurrences_count ON public.entity_cooccurrences USING btree (cooccurrence_count DESC);


--
-- Name: idx_entity_cooccurrences_entity1; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_entity_cooccurrences_entity1 ON public.entity_cooccurrences USING btree (entity_id_1);


--
-- Name: idx_entity_cooccurrences_entity2; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_entity_cooccurrences_entity2 ON public.entity_cooccurrences USING btree (entity_id_2);


--
-- Name: idx_entity_maintenance_queue_bank_enqueued; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_entity_maintenance_queue_bank_enqueued ON public.entity_maintenance_queue USING btree (bank_id, enqueued_at);


--
-- Name: idx_graph_maintenance_queue_bank_enqueued; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_graph_maintenance_queue_bank_enqueued ON public.graph_maintenance_queue USING btree (bank_id, enqueued_at);


--
-- Name: idx_invalidated_mu_bank; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_invalidated_mu_bank ON public.invalidated_memory_units USING btree (bank_id, invalidated_at);


--
-- Name: idx_invalidated_mu_id; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_invalidated_mu_id ON public.invalidated_memory_units USING btree (id);


--
-- Name: idx_kb_documents_source; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_kb_documents_source ON public.kb_documents USING btree (bank_id, source_document_id) WHERE (source_document_id IS NOT NULL);


--
-- Name: idx_kb_documents_tags; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_kb_documents_tags ON public.kb_documents USING gin (tags);


--
-- Name: idx_kb_documents_updated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_kb_documents_updated ON public.kb_documents USING btree (bank_id, updated_at DESC);


--
-- Name: idx_kb_passages_bank; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_kb_passages_bank ON public.kb_passages USING btree (bank_id);


--
-- Name: idx_kb_passages_search; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_kb_passages_search ON public.kb_passages USING gin (search_vector);


--
-- Name: idx_kp_bank_parent; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_kp_bank_parent ON public.knowledge_pages USING btree (bank_id, parent_id, sort_order);


--
-- Name: idx_llm_requests_bank_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_llm_requests_bank_started ON public.llm_requests USING btree (bank_id, started_at DESC);


--
-- Name: idx_llm_requests_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_llm_requests_started ON public.llm_requests USING btree (started_at DESC);


--
-- Name: idx_llm_requests_status_started; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_llm_requests_status_started ON public.llm_requests USING btree (status, started_at DESC);


--
-- Name: idx_llm_requests_trace; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_llm_requests_trace ON public.llm_requests USING btree (bank_id, trace_id, started_at);


--
-- Name: idx_memory_links_bank_id_link_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_links_bank_id_link_type ON public.memory_links USING btree (bank_id, link_type);


--
-- Name: idx_memory_links_entity; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_links_entity ON public.memory_links USING btree (entity_id);


--
-- Name: idx_memory_links_from_type_weight; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_links_from_type_weight ON public.memory_links USING btree (from_unit_id, link_type, weight DESC);


--
-- Name: idx_memory_links_to_type_weight; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_links_to_type_weight ON public.memory_links USING btree (to_unit_id, link_type, weight DESC);


--
-- Name: idx_memory_links_unique; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_memory_links_unique ON public.memory_links USING btree (from_unit_id, to_unit_id, link_type, COALESCE(entity_id, '00000000-0000-0000-0000-000000000000'::uuid));


--
-- Name: idx_memory_units_bank_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_date ON public.memory_units USING btree (bank_id, event_date DESC);


--
-- Name: idx_memory_units_bank_fact_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_fact_type ON public.memory_units USING btree (bank_id, fact_type);


--
-- Name: idx_memory_units_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_id ON public.memory_units USING btree (bank_id);


--
-- Name: idx_memory_units_bank_mentioned_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_mentioned_at ON public.memory_units USING btree (bank_id, fact_type, mentioned_at) WHERE (mentioned_at IS NOT NULL);


--
-- Name: idx_memory_units_bank_occurred_end; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_occurred_end ON public.memory_units USING btree (bank_id, fact_type, occurred_end) WHERE (occurred_end IS NOT NULL);


--
-- Name: idx_memory_units_bank_occurred_start; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_occurred_start ON public.memory_units USING btree (bank_id, fact_type, occurred_start) WHERE (occurred_start IS NOT NULL);


--
-- Name: idx_memory_units_bank_type_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_type_date ON public.memory_units USING btree (bank_id, fact_type, event_date DESC);


--
-- Name: idx_memory_units_bank_updated_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_bank_updated_at ON public.memory_units USING btree (bank_id, updated_at DESC);


--
-- Name: idx_memory_units_chunk_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_chunk_id ON public.memory_units USING btree (chunk_id);


--
-- Name: idx_memory_units_consolidation_failed; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_consolidation_failed ON public.memory_units USING btree (bank_id, consolidation_failed_at) WHERE ((consolidation_failed_at IS NOT NULL) AND (fact_type = ANY (ARRAY['experience'::text, 'world'::text])));


--
-- Name: idx_memory_units_document_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_document_id ON public.memory_units USING btree (document_id);


--
-- Name: idx_memory_units_event_date; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_event_date ON public.memory_units USING btree (event_date DESC);


--
-- Name: idx_memory_units_fact_type; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_fact_type ON public.memory_units USING btree (fact_type);


--
-- Name: idx_memory_units_observations; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_observations ON public.memory_units USING btree (bank_id, fact_type) WHERE (fact_type = 'observation'::text);


--
-- Name: idx_memory_units_source_memory_ids; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_source_memory_ids ON public.memory_units USING gin (source_memory_ids) WITH (fastupdate=off) WHERE (source_memory_ids IS NOT NULL);


--
-- Name: idx_memory_units_tags; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_tags ON public.memory_units USING gin (tags);


--
-- Name: idx_memory_units_text_search; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_text_search ON public.memory_units USING gin (search_vector);


--
-- Name: idx_memory_units_unconsolidated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_memory_units_unconsolidated ON public.memory_units USING btree (bank_id, created_at) WHERE ((consolidated_at IS NULL) AND (fact_type = ANY (ARRAY['experience'::text, 'world'::text])));


--
-- Name: idx_mental_models_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_bank_id ON public.mental_models USING btree (bank_id);


--
-- Name: idx_mental_models_cron; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_cron ON public.mental_models USING btree (bank_id) WHERE (COALESCE((trigger ->> 'refresh_cron'::text), ''::text) <> ''::text);


--
-- Name: idx_mental_models_embedding; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_embedding ON public.mental_models USING hnsw (embedding public.vector_cosine_ops);


--
-- Name: idx_mental_models_full_refresh_cron; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_full_refresh_cron ON public.mental_models USING btree (bank_id) WHERE (COALESCE((trigger ->> 'full_refresh_cron'::text), ''::text) <> ''::text);


--
-- Name: idx_mental_models_subtype; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_subtype ON public.mental_models USING btree (bank_id, subtype);


--
-- Name: idx_mental_models_tags; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_tags ON public.mental_models USING gin (tags);


--
-- Name: idx_mental_models_text_search; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mental_models_text_search ON public.mental_models USING gin (search_vector);


--
-- Name: idx_mm_history_model; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_mm_history_model ON public.mental_model_history USING btree (bank_id, mental_model_id, changed_at DESC, id DESC);


--
-- Name: idx_observation_history_obs; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_observation_history_obs ON public.observation_history USING btree (observation_id, changed_at DESC, id DESC);


--
-- Name: idx_session_moments_at; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_session_moments_at ON public.session_moments USING btree (at);


--
-- Name: idx_session_moments_thought_number; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_session_moments_thought_number ON public.session_moments USING btree (bank_id, thought_number) WHERE (thought_number IS NOT NULL);


--
-- Name: idx_session_turns_created; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_session_turns_created ON public.session_turns USING btree (created_at);


--
-- Name: idx_session_turns_message; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX idx_session_turns_message ON public.session_turns USING btree (bank_id, session_id, message_id);


--
-- Name: idx_session_turns_text_search; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_session_turns_text_search ON public.session_turns USING gin (bank_id, search_vector) WITH (fastupdate=off);


--
-- Name: idx_sessions_bank_updated; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_sessions_bank_updated ON public.sessions USING btree (bank_id, updated_at DESC);


--
-- Name: idx_unit_entities_entity_unit; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_unit_entities_entity_unit ON public.unit_entities USING btree (entity_id, unit_id);


--
-- Name: idx_unit_entities_unit; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_unit_entities_unit ON public.unit_entities USING btree (unit_id);


--
-- Name: idx_webhooks_bank_id; Type: INDEX; Schema: public; Owner: -
--

CREATE INDEX idx_webhooks_bank_id ON public.webhooks USING btree (bank_id);


--
-- Name: uq_attachments_short_id; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_attachments_short_id ON public.attachments USING btree (bank_id, document_id, short_id);


--
-- Name: uq_kp_folder_pagename; Type: INDEX; Schema: public; Owner: -
--

CREATE UNIQUE INDEX uq_kp_folder_pagename ON public.knowledge_pages USING btree (bank_id, COALESCE(parent_id, ''::character varying), lower(name)) WHERE ((kind)::text = 'page'::text);


--
-- Name: bank_aliases bank_aliases_bank_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.bank_aliases
    ADD CONSTRAINT bank_aliases_bank_id_fkey FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: chunks chunks_document_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.chunks
    ADD CONSTRAINT chunks_document_fkey FOREIGN KEY (document_id, bank_id) REFERENCES public.documents(id, bank_id) ON DELETE CASCADE;


--
-- Name: async_operations fk_async_operations_bank_id; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.async_operations
    ADD CONSTRAINT fk_async_operations_bank_id FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: attachments fk_attachments_bank; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.attachments
    ADD CONSTRAINT fk_attachments_bank FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: directives fk_directives_bank_id; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.directives
    ADD CONSTRAINT fk_directives_bank_id FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: entity_cooccurrences fk_entity_cooccurrences_entity_id_1_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_cooccurrences
    ADD CONSTRAINT fk_entity_cooccurrences_entity_id_1_entities FOREIGN KEY (entity_id_1) REFERENCES public.entities(id) ON DELETE CASCADE;


--
-- Name: entity_cooccurrences fk_entity_cooccurrences_entity_id_2_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.entity_cooccurrences
    ADD CONSTRAINT fk_entity_cooccurrences_entity_id_2_entities FOREIGN KEY (entity_id_2) REFERENCES public.entities(id) ON DELETE CASCADE;


--
-- Name: knowledge_pages fk_kp_bank; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.knowledge_pages
    ADD CONSTRAINT fk_kp_bank FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: knowledge_pages fk_kp_mm; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.knowledge_pages
    ADD CONSTRAINT fk_kp_mm FOREIGN KEY (mental_model_id, bank_id) REFERENCES public.mental_models(id, bank_id) ON DELETE CASCADE;


--
-- Name: knowledge_pages fk_kp_parent; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.knowledge_pages
    ADD CONSTRAINT fk_kp_parent FOREIGN KEY (parent_id) REFERENCES public.knowledge_pages(id) ON DELETE CASCADE;


--
-- Name: memory_links fk_memory_links_entity_id_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_links
    ADD CONSTRAINT fk_memory_links_entity_id_entities FOREIGN KEY (entity_id) REFERENCES public.entities(id) ON DELETE CASCADE;


--
-- Name: memory_links fk_memory_links_from_unit_id_memory_units; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_links
    ADD CONSTRAINT fk_memory_links_from_unit_id_memory_units FOREIGN KEY (from_unit_id) REFERENCES public.memory_units(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED;


--
-- Name: memory_links fk_memory_links_to_unit_id_memory_units; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_links
    ADD CONSTRAINT fk_memory_links_to_unit_id_memory_units FOREIGN KEY (to_unit_id) REFERENCES public.memory_units(id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED;


--
-- Name: mental_models fk_mental_models_bank_id; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.mental_models
    ADD CONSTRAINT fk_mental_models_bank_id FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: unit_entities fk_unit_entities_entity_id_entities; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.unit_entities
    ADD CONSTRAINT fk_unit_entities_entity_id_entities FOREIGN KEY (entity_id) REFERENCES public.entities(id) ON DELETE CASCADE;


--
-- Name: unit_entities fk_unit_entities_unit_id_memory_units; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.unit_entities
    ADD CONSTRAINT fk_unit_entities_unit_id_memory_units FOREIGN KEY (unit_id) REFERENCES public.memory_units(id) ON DELETE CASCADE;


--
-- Name: webhooks fk_webhooks_bank_id; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.webhooks
    ADD CONSTRAINT fk_webhooks_bank_id FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: invalidated_memory_units invalidated_mu_document_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.invalidated_memory_units
    ADD CONSTRAINT invalidated_mu_document_fkey FOREIGN KEY (document_id, bank_id) REFERENCES public.documents(id, bank_id) ON DELETE CASCADE;


--
-- Name: kb_documents kb_documents_bank_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_documents
    ADD CONSTRAINT kb_documents_bank_id_fkey FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: kb_passage_vectors kb_passage_vectors_bank_id_document_id_idx_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_passage_vectors
    ADD CONSTRAINT kb_passage_vectors_bank_id_document_id_idx_fkey FOREIGN KEY (bank_id, document_id, idx) REFERENCES public.kb_passages(bank_id, document_id, idx) ON DELETE CASCADE;


--
-- Name: kb_passages kb_passages_bank_id_document_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_passages
    ADD CONSTRAINT kb_passages_bank_id_document_id_fkey FOREIGN KEY (bank_id, document_id) REFERENCES public.kb_documents(bank_id, document_id) ON DELETE CASCADE;


--
-- Name: kb_staged_passage_vectors kb_staged_passage_vectors_bank_id_document_id_idx_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_staged_passage_vectors
    ADD CONSTRAINT kb_staged_passage_vectors_bank_id_document_id_idx_fkey FOREIGN KEY (bank_id, document_id, idx) REFERENCES public.kb_staged_passages(bank_id, document_id, idx) ON DELETE CASCADE;


--
-- Name: kb_staged_passages kb_staged_passages_bank_id_document_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.kb_staged_passages
    ADD CONSTRAINT kb_staged_passages_bank_id_document_id_fkey FOREIGN KEY (bank_id, document_id) REFERENCES public.kb_documents(bank_id, document_id) ON DELETE CASCADE;


--
-- Name: memory_units memory_units_chunk_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_units
    ADD CONSTRAINT memory_units_chunk_fkey FOREIGN KEY (chunk_id) REFERENCES public.chunks(chunk_id) ON DELETE CASCADE;


--
-- Name: memory_units memory_units_document_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.memory_units
    ADD CONSTRAINT memory_units_document_fkey FOREIGN KEY (document_id, bank_id) REFERENCES public.documents(id, bank_id) ON DELETE CASCADE;


--
-- Name: mental_model_history mental_model_history_mental_model_id_bank_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.mental_model_history
    ADD CONSTRAINT mental_model_history_mental_model_id_bank_id_fkey FOREIGN KEY (mental_model_id, bank_id) REFERENCES public.mental_models(id, bank_id) ON DELETE CASCADE;


--
-- Name: session_moments session_moments_bank_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.session_moments
    ADD CONSTRAINT session_moments_bank_id_fkey FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: session_turns session_turns_bank_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.session_turns
    ADD CONSTRAINT session_turns_bank_id_fkey FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- Name: sessions sessions_bank_id_fkey; Type: FK CONSTRAINT; Schema: public; Owner: -
--

ALTER TABLE ONLY public.sessions
    ADD CONSTRAINT sessions_bank_id_fkey FOREIGN KEY (bank_id) REFERENCES public.banks(bank_id) ON DELETE CASCADE;


--
-- PostgreSQL database dump complete
--

\unrestrict 2ZQ1ugHSHxy0ZrtnoKkrkzwRwx7pq1eLWBr543a5oHE8wAr2ahvpCvGn8yHn22V

