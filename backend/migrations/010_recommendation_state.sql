BEGIN;
CREATE TABLE public.policy_users (
    user_id uuid PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    ltm jsonb NOT NULL, version bigint NOT NULL DEFAULT 0
);
CREATE TABLE public.policy_sessions (
    session_id uuid PRIMARY KEY REFERENCES public.sessions(session_id) ON DELETE CASCADE,
    user_id uuid NOT NULL REFERENCES public.policy_users(user_id) ON DELETE CASCADE,
    closed_at timestamptz, state jsonb NOT NULL, version bigint NOT NULL DEFAULT 0
);
-- A legacy registration retry can reopen sessions. Adaptive session finality is monotonic.
CREATE FUNCTION public.policy_capture_session_close() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE public.policy_sessions SET closed_at=NEW.ended_at
      WHERE session_id=NEW.session_id AND closed_at IS NULL;
    RETURN NEW;
END;
$$;
CREATE TRIGGER policy_session_closed AFTER UPDATE OF ended_at ON public.sessions
FOR EACH ROW WHEN (NEW.ended_at IS NOT NULL) EXECUTE FUNCTION public.policy_capture_session_close();
CREATE INDEX policy_sessions_user ON public.policy_sessions(user_id);
CREATE TABLE public.policy_decisions (
    decision_id uuid PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES public.policy_sessions(session_id) ON DELETE CASCADE,
    action smallint NOT NULL CHECK(action BETWEEN 0 AND 3),
    video_id text NOT NULL REFERENCES public.videos(video_id),
    features jsonb NOT NULL CHECK(jsonb_array_length(features)=19),
    semantic_cost double precision NOT NULL CHECK(semantic_cost BETWEEN 0 AND 1),
    affective_cost double precision NOT NULL CHECK(affective_cost BETWEEN 0 AND 1),
    policy_version text NOT NULL, session_version bigint NOT NULL, user_version bigint NOT NULL,
    recommended_at timestamptz NOT NULL DEFAULT now(),
    display_event uuid UNIQUE REFERENCES public.interactions(interaction_id),
    terminal_event uuid UNIQUE REFERENCES public.interactions(interaction_id),
    like_observable boolean, feedback jsonb, reward jsonb,
    finalized_at timestamptz,
    CHECK ((terminal_event IS NULL) = (reward IS NULL)),
    CHECK (terminal_event IS NULL OR display_event IS NOT NULL)
);
CREATE UNIQUE INDEX policy_display_once ON public.policy_decisions(session_id,video_id)
    WHERE display_event IS NOT NULL;
CREATE UNIQUE INDEX policy_one_pending_display ON public.policy_decisions(session_id)
    WHERE display_event IS NOT NULL AND terminal_event IS NULL;
CREATE INDEX policy_interaction_decision ON public.interactions(session_id,(metadata->>'decision_id'))
    WHERE metadata ? 'decision_id';
ALTER TABLE public.policy_users ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.policy_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.policy_decisions ENABLE ROW LEVEL SECURITY;
COMMIT;
