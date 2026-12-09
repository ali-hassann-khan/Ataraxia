"""Launch against the dedicated local Supabase CLI stack (run from repo root)."""
import argparse
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit

import uvicorn
from psycopg_pool import ConnectionPool

ROOT = Path(__file__).resolve().parents[1]
STACK = Path.home() / ".local/share/ataraxia-manual"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lan", action="store_true", help="Expose the API to a phone on a trusted LAN")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
status = subprocess.check_output(["supabase", "status", "-o", "env"], cwd=STACK, text=True)
from dotenv import dotenv_values
from io import StringIO
values = dotenv_values(stream=StringIO(status))
db, api = values["DB_URL"], values["API_URL"]
if (urlsplit(db).hostname != "127.0.0.1" or urlsplit(db).port != 54322
        or urlsplit(api).hostname != "127.0.0.1" or urlsplit(api).port != 54321):
    raise SystemExit("Expected the dedicated loopback stack on ports 54321/54322")
os.environ.update(SUPABASE_DB_URL=db, DATABASE_URL=db, SUPABASE_URL=api,
                  SUPABASE_KEY=values["ANON_KEY"], ATARAXIA_ADAPTIVE_FEED="true",
                  ATARAXIA_POLICY_CHECKPOINT="", ATARAXIA_CATALOGUE_PACKAGE="")
os.chdir(ROOT)
import sys
sys.path.insert(0, str(ROOT))
from backend.video_data import db_pool
from backend.recommendation.policy import worker_resources

# The deployment pool requires TLS. Local Supabase can also use plaintext loopback.
worker_resources()
pool = ConnectionPool(db, min_size=1, max_size=5, open=False,
                      kwargs={"autocommit": True, "sslmode": "prefer"})
pool.open(wait=True, timeout=10)
with pool.connection() as conn:
    conn.execute("SELECT 1 FROM public.policy_decisions, public.policy_sessions, public.policy_users LIMIT 0")
    if not conn.execute("SELECT count(*) FROM public.videos WHERE availability='s3_verified'").fetchone()[0]:
        raise SystemExit("Populate the isolated catalogue before launch")
db_pool._pool = pool
uvicorn.run("backend.main:app", host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port, proxy_headers=False)
