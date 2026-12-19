-- D-088: materialize only the normalized UUIDs cited by memory groups. The
-- generated column follows all clients' writes to reflect_response, including
-- Python, and tolerates malformed legacy JSON without accepting invalid IDs.
CREATE OR REPLACE FUNCTION hs_model_citation_ids(response jsonb) RETURNS uuid[]
LANGUAGE sql IMMUTABLE PARALLEL SAFE SET search_path = pg_catalog AS $$
    WITH source AS (
        SELECT item->>'id' AS raw
        FROM jsonb_each(CASE WHEN jsonb_typeof(response->'based_on')='object'
            THEN response->'based_on' ELSE '{}'::jsonb END) AS g(kind,entries)
        CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(g.entries)='array'
            THEN g.entries ELSE '[]'::jsonb END) item
        WHERE g.kind IN ('world','experience','observation','memories')
            AND jsonb_typeof(item->'id')='string'
    ), normalized AS (
        SELECT CASE
            WHEN octet_length(raw)=32 AND raw ~ '^[0-9a-fA-F]{32}$' THEN raw::uuid
            WHEN octet_length(raw)=36 AND raw ~ '^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$' THEN raw::uuid
            WHEN octet_length(raw)=38 AND left(raw,1)='{' AND right(raw,1)='}'
                AND substr(raw,2,36) ~ '^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$' THEN substr(raw,2,36)::uuid
            WHEN octet_length(raw)=45 AND lower(left(raw,9) COLLATE "C")='urn:uuid:'
                AND substr(raw,10) ~ '^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$' THEN substr(raw,10)::uuid
            END AS id FROM source
    )
    SELECT coalesce(array_agg(DISTINCT id) FILTER (WHERE id IS NOT NULL),'{}'::uuid[]) FROM normalized;
$$;
ALTER TABLE mental_models ADD COLUMN IF NOT EXISTS hs_citation_ids uuid[]
    GENERATED ALWAYS AS (hs_model_citation_ids(reflect_response)) STORED;
