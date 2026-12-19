-- D-087: an opaque internal revision protects optimistic refresh and page/CRUD
-- writes without retransmitting the baseline document, trace and embedding.
-- Existing Python clients may continue to write the ordinary model columns.
ALTER TABLE mental_models ADD COLUMN IF NOT EXISTS hs_revision uuid NOT NULL DEFAULT gen_random_uuid();

CREATE OR REPLACE FUNCTION hs_bump_mental_model_revision() RETURNS trigger
LANGUAGE plpgsql SET search_path = pg_catalog AS $$
BEGIN
    NEW.hs_revision := gen_random_uuid();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS hs_mental_model_revision ON mental_models;
CREATE TRIGGER hs_mental_model_revision BEFORE UPDATE ON mental_models
FOR EACH ROW EXECUTE FUNCTION hs_bump_mental_model_revision();
