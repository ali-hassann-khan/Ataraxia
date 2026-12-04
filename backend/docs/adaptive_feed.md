# Adaptive progressive feed

The API defaults to balanced delivery. An adaptive-capable client registers an
interaction session and supplies its UUID on GET /recommendations/feed.
ATARAXIA_ADAPTIVE_FEED=true opts the backend in. Supply the pinned artifact
package and checkpoint with ATARAXIA_CATALOGUE_PACKAGE and
ATARAXIA_POLICY_CHECKPOINT. The next request supplies the finalized decision
UUID as the after parameter. A 409 requires resolving the pending interaction.
The media_preload hint only authorizes playback caching. Its video may never
be selected. The frozen policy version is recorded on the decision and mobile
impression events carry feed_strategy for adaptive and balanced responses.

Migration 010 must follow the interaction and explicit-feedback migrations.
Use a server-only database role. Review SELECT/INSERT/UPDATE on policy_users,
policy_sessions and policy_decisions, existing authenticated session, video,
interaction and feedback access, and policy_sessions UPDATE for the session
close trigger. Migration 010 enables RLS without client policies. A role
subject to RLS requires server-role-specific policies as well as table grants.
Verify migration with the deployment role in staging. Do not grant these
tables to anon or authenticated mobile roles. Use the existing authenticated
API for playback and events. Drain in-flight adaptive sessions before removing
the migration or model package.
