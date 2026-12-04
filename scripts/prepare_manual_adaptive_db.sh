#!/bin/bash
# Run once against a fresh, dedicated local CLI stack.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HOME/.local/share/ataraxia-manual"
supabase status >/dev/null
dest='postgresql://postgres:postgres@127.0.0.1:54322/postgres'
psql_local() { psql -X -v ON_ERROR_STOP=1 "$dest" "$@"; }
[[ "$(psql_local -Atc "SELECT current_setting('server_version_num')::int >= 170000 AND to_regclass('auth.users') IS NOT NULL AND to_regclass('public.videos') IS NULL")" == t ]] || { echo 'Expected a fresh local Supabase PostgreSQL 17+ database'; exit 1; }
psql_local -c 'CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions'
# Copy application schema and catalogue only. Omit users and saved preferences.
# Use PG restore TOC rather than dropping the existing public schema.
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
pg_dump --host=/tmp --port=5432 --dbname=ataraxia_backup_20261109t193806z --format=custom --schema=public --exclude-table-data=public.user_interest_preferences --file="$tmp/catalogue.dump"
pg_restore -l "$tmp/catalogue.dump" | sed '/ SCHEMA - public /d' > "$tmp/restore.list"
pg_restore --no-owner --no-privileges --single-transaction --use-list="$tmp/restore.list" --dbname="$dest" "$tmp/catalogue.dump"
for migration in "$repo"/backend/migrations/00{4,5,6,7,8,9}_*.sql "$repo"/backend/migrations/010_recommendation_state.sql; do
    psql_local -f "$migration"
done
psql_local -c 'REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC, anon, authenticated, service_role'
