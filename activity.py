import psycopg

# life.py가 init()으로 연결을 넣어 줌. None이면 저장하지 않음
DB = None

def init(db):
    global DB
    DB = db

# 시작한 일을 "하는 중"으로 기록하고 그 번호를 돌려줌 (저장 못 하면 None)
def start(started_at, place, action, said, book):
    if DB is None:
        return None
    try:
        return DB.execute(
            "INSERT INTO activities (started_at, place, action, said, book) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (started_at, place, action, said or None, book),
        ).fetchone()[0] # 튜플의 첫 번째 값(id)을 받음
    except psycopg.OperationalError:
        return None


# 끝난 일에 끝난 시각, 상태, 결과를 채움
def finish(activity_id, ended_at, status, page=None, memory_ids=None, thought=None):
    if activity_id is None:  # 시작을 저장하지 못한 일
        return
    try:
        DB.execute(
            "UPDATE activities "
            "SET ended_at = %s, status = %s, page = %s, memory_ids = %s, thought = %s "
            "WHERE id = %s",
            (ended_at, status, page, memory_ids, thought or None, activity_id),
        )
    except psycopg.OperationalError:
        pass