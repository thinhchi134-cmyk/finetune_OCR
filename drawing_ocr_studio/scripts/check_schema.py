"""Compare the real workspace DB schema against the current SQLAlchemy models."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import inspect
from backend.database.models import Base

db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("workspace/studio.db")
conn = sqlite3.connect(str(db_path))
cur = conn.cursor()

cur.execute("PRAGMA user_version")
print("user_version:", cur.fetchone()[0])

tables = {r[0] for r in cur.execute(
    "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
problems = []
for table in Base.metadata.tables:
    if table not in tables:
        problems.append(f"MISSING TABLE {table}")
        continue
    db_cols = {r[1] for r in cur.execute(f"PRAGMA table_info({table})")}
    model_cols = {c.name for c in Base.metadata.tables[table].columns}
    missing = model_cols - db_cols
    if missing:
        problems.append(f"{table}: missing columns {sorted(missing)}")

print("problems:", problems if problems else "none — schema matches models")
conn.close()
sys.exit(1 if problems else 0)