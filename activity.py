import psycopg

from psycopg.rows import dict_row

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


# 꺼질 때 "하는 중"으로 남은 기록을 "멈춤"으로 고침 (언제 꺼졌는지는 몰라서 끝난 시각은 비워 둠)
def close_unfinished():
    if DB is None:
        return
    try:
        DB.execute("UPDATE activities SET status = 'stopped' WHERE status = 'doing'")
    except psycopg.OperationalError:
        pass


# 최근 기록 n개를 오래된 순서로 돌려줌. 떠올린 기억은 숨기지 않은 것만 문장으로 붙임
def recent(n=10):
    if DB is None:
        return []
    try:
        rows = DB.cursor(row_factory=dict_row).execute(
            "SELECT started_at, ended_at, place, action, said, book, page, thought, status, "
            "ARRAY(SELECT content FROM memories "
            "      WHERE id = ANY(activities.memory_ids) AND deleted_at IS NULL) AS facts "
            "FROM activities ORDER BY id DESC LIMIT %s",
            (n,),
        ).fetchall()
    except psycopg.OperationalError:
        return []
    return rows[::-1]  # 최신순으로 꺼냈으니 뒤집어서 오래된 순서로


# 문서마다 다음에 읽을 부분: 끝까지 읽은 마지막 부분 번호
def bookmarks():
    if DB is None:
        return {}
    try:
        rows = DB.execute(
            "SELECT DISTINCT ON (book) book, page FROM activities "
            "WHERE status = 'done' AND page IS NOT NULL "
            "ORDER BY book, id DESC"
        ).fetchall()
    except psycopg.OperationalError:
        return {}
    return dict(rows)


# 가장 최근에 떠올린 기억 번호들
def last_memory_ids():
    if DB is None:
        return []
    try:
        row = DB.execute(
            "SELECT memory_ids FROM activities "
            "WHERE memory_ids IS NOT NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
    except psycopg.OperationalError:
        return []
    return row[0] if row else []


# 행동 기록 하나를 케이에게 보여 줄 한 줄로 바꿈
def describe(a):
    start = a["started_at"].astimezone()  # DB의 세계 표준시를 한국 시간으로
    end = f"{a['ended_at'].astimezone():%H:%M}" if a["ended_at"] else "?"
    text = f"- {start:%m-%d %H:%M}~{end} {a['place']}에서 {a['action']}"
    if a["status"] == "stopped":
        text += " (하다가 멈춤)"
    if a["said"]:
        text += f' / 한 말: "{a["said"]}"'
    if a["thought"]:
        if a["page"]:
            text += f" / [읽음] {a['book']} {a['page']}부분"
        elif a["facts"]:
            text += f" / [기억] {' / '.join(a['facts'])}"
        text += f" / 든 생각: {a['thought']}"
    return text