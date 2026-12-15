import os
import re
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

MIGRATIONS = Path(__file__).parent / "db" / "migrations"


# version : V 파일 번호
# filename : 파일 이름으로, 나중에 사람이 볼 때 알아보기 쉽게 저장
# applied_at : 실행한 시각(저장한 값이 없다면 현재 시간 들어감)
def ensure_history(db):
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_history (
            version    INT PRIMARY KEY,
            filename   TEXT NOT NULL,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    rows = db.execute("SELECT version FROM schema_history").fetchall()
    return {version for (version,) in rows}

# V번호__이름.sql 파일을 찾아 (번호, 경로) 목록을 번호 순으로 돌려줌
def find_migrations():
    files = []
    for path in MIGRATIONS.glob("V*__*.sql"):
        match = re.match(r"V(\d+)__", path.name)
        if match:
            files.append((int(match.group(1)), path))
    return sorted(files)


def migrate(db):
    done = ensure_history(db)
    for version, path in find_migrations():
        if version in done:
            continue
        sql = path.read_text(encoding="utf-8")
        try:
            with db.transaction():
                db.execute(sql)
                db.execute(
                    "INSERT INTO schema_history (version, filename) VALUES (%s, %s)",
                    (version, path.name),
                )
        except psycopg.Error as e:
            print(f"[마이그레이션] V{version} 실패, 바뀐 것 없음: {e}")
            raise SystemExit
        print(f"[마이그레이션] V{version} 실행함: {path.name}")


def baseline(db, version):
    ensure_history(db)
    for v, path in find_migrations():
        if v == version:
            db.execute(
                "INSERT INTO schema_history (version, filename) VALUES (%s, %s) "
                "ON CONFLICT (version) DO NOTHING",
                (v, path.name),
            )
            print(f"[마이그레이션] V{v} 실행한 것으로 기록함 (baseline)")
            return
    print(f"[마이그레이션] V{version} 파일이 없어요.")


if __name__ == "__main__":
    load_dotenv(Path(__file__).with_name(".env"))
    try:
        db = psycopg.connect(
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT"),
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            autocommit=True,
        )
    except psycopg.OperationalError:
        print("DB에 연결할 수 없어요. SSH 터널이 열려 있는지 확인하세요.")
        raise SystemExit

    if len(sys.argv) == 3 and sys.argv[1] == "--baseline":
        baseline(db, int(sys.argv[2]))
    else:
        migrate(db)