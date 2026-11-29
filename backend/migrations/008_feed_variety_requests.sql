-- Ataraxia: feed-level "Show Something Different" requests.
-- PREPARED ONLY: do not apply until explicitly approved.
-- The backend must submit requests through FastAPI using its trusted
-- PostgreSQL connection. Mobile clients must not write this table directly.

BEGIN;

SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

CREATE TABLE public.feed_variety_requests (
    request_id uuid PRIMARY KEY,
    user_id uuid NOT NULL
        REFERENCES auth.users(id) ON DELETE CASCADE,
    session_id uuid NOT NULL
        REFERENCES public.sessions(session_id) ON DELETE CASCADE,
    request_type text NOT NULL,
    requested_at timestamptz NOT NULL DEFAULT now(),

    CONSTRAINT feed_variety_requests_valid_type
        CHECK (request_type = 'show_something_different')
);

COMMENT ON TABLE public.feed_variety_requests IS
    'Feed-level variety requests submitted by authenticated users.';
COMMENT ON COLUMN public.feed_variety_requests.requested_at IS
    'Server-generated timestamp when the request was recorded.';

CREATE INDEX feed_variety_requests_user_requested_idx
    ON public.feed_variety_requests (user_id, requested_at DESC);

CREATE INDEX feed_variety_requests_session_requested_idx
    ON public.feed_variety_requests (session_id, requested_at DESC);

ALTER TABLE public.feed_variety_requests
    ENABLE ROW LEVEL SECURITY;

REVOKE ALL PRIVILEGES ON TABLE public.feed_variety_requests
    FROM PUBLIC, anon, authenticated, service_role;

DO $$
DECLARE
    role_name text;
    privilege_name text;
BEGIN
    FOREACH role_name IN ARRAY ARRAY['anon', 'authenticated', 'service_role'] LOOP
        FOREACH privilege_name IN ARRAY ARRAY[
            'SELECT', 'INSERT', 'UPDATE', 'DELETE',
            'TRUNCATE', 'REFERENCES', 'TRIGGER', 'MAINTAIN'
        ] LOOP
            IF has_table_privilege(
                role_name,
                'public.feed_variety_requests',
                privilege_name
            ) THEN
                RAISE EXCEPTION
                    'Unexpected privilege: role %, privilege %',
                    role_name, privilege_name;
            END IF;
        END LOOP;
    END LOOP;
END
$$;

COMMIT;

-- Read-only verification after an approved application:
-- SELECT table_name
-- FROM information_schema.tables
-- WHERE table_schema = 'public'
--   AND table_name = 'feed_variety_requests';
--
-- SELECT tablename, rowsecurity
-- FROM pg_tables
-- WHERE schemaname = 'public'
--   AND tablename = 'feed_variety_requests';
