-- One optional satisfaction survey per viewing session.
-- This migration must be reviewed and applied manually.

CREATE TABLE public.session_satisfaction_surveys (
    survey_id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    session_id UUID NOT NULL UNIQUE
        REFERENCES public.sessions(session_id) ON DELETE CASCADE,

    recommendation_satisfaction SMALLINT NOT NULL
        CHECK (recommendation_satisfaction BETWEEN 1 AND 5),

    content_repetitiveness SMALLINT NOT NULL
        CHECK (content_repetitiveness BETWEEN 1 AND 5),

    perceived_feed_control SMALLINT NOT NULL
        CHECK (perceived_feed_control BETWEEN 1 AND 5),

    submitted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX session_satisfaction_surveys_user_submitted_idx
    ON public.session_satisfaction_surveys (user_id, submitted_at DESC);

ALTER TABLE public.session_satisfaction_surveys
    ENABLE ROW LEVEL SECURITY;

REVOKE ALL ON TABLE public.session_satisfaction_surveys
    FROM PUBLIC, anon, authenticated, service_role;
