import psycopg

import timeutil
from datetime import datetime, timedelta
from psycopg.rows import dict_row

# life.py, chat.py가 init()으로 연결을 넣어 줌. None이면 저장하지 않음
DB = None

def init(db):
    global DB
    DB = db

# 시작한 일을 "하는 중"으로 기록하고 그 번호를 돌려줌 (저장 못 하면 None)
def start(started_at, place, action, said, book, document_id=None, revision=None):
    if DB is None:
        return None
    try:
        return DB.execute(
            "INSERT INTO activities (started_at, place, action, said, book, document_id, revision) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (started_at, place, action, said or None, book, document_id, revision),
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


# 케이에게 보여 줄 기록의 칸들 (describe가 쓰는 것). 떠올린 기억은 숨기지 않은 것만 문장으로 붙임
COLUMNS = (
    "started_at, ended_at, place, action, said, book, page, thought, status, "
    "ARRAY(SELECT content FROM memories "
    "      WHERE id = ANY(activities.memory_ids) AND deleted_at IS NULL) AS facts "
)


# 최근 기록 n개를 오래된 순서로 돌려줌. 불러오지 못하면 None (기록이 없으면 빈 리스트)
# 떠올린 기억은 숨기지 않은 것만 문장으로 붙임
def recent(n=10):
    if DB is None:
        return None
    try:
        rows = DB.cursor(row_factory=dict_row).execute(
            "SELECT " + COLUMNS + "FROM activities ORDER BY id DESC LIMIT %s",
            (n,),
        ).fetchall()
    except psycopg.OperationalError:
        return None
    return rows[::-1] # 최신순으로 꺼냈으니 뒤집어서 오래된 순서로


# 그날(한국 시간 0시~다음 날 0시)에 걸친 기록을 오래된 순서로 돌려줌. 최근 n개까지
# 불러오지 못하면 None, 날짜 모양이 틀리면 ValueError
def on_date(day, n=40):
    start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timeutil.KST)
    end = start + timedelta(days=1)
    if DB is None:
        return None
    try:
        rows = DB.cursor(row_factory=dict_row).execute(
            "SELECT " + COLUMNS + ", COUNT(*) OVER () AS total "
            "FROM activities "
            "WHERE started_at < %s AND COALESCE(ended_at, started_at) >= %s "
            "ORDER BY id DESC LIMIT %s",
            (end, start, n),
        ).fetchall()
    except psycopg.OperationalError:
        return None
    return rows[::-1]


# 문서마다 마지막으로 끝까지 읽은 부분 → {document_id: (revision, page)}
# life는 지금 문서의 revision과 같을 때만 이어 읽고, 다르면 처음부터 (page는 1부터)
def bookmarks():
    if DB is None:
        return {}
    try:
        rows = DB.execute(
            "SELECT DISTINCT ON (document_id) document_id, revision, page FROM activities "
            "WHERE status = 'done' AND page IS NOT NULL AND document_id IS NOT NULL "
            "ORDER BY document_id, id DESC"
        ).fetchall()
    except psycopg.OperationalError:
        return {}
    return {document_id: (revision, page) for document_id, revision, page in rows}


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
    start = a["started_at"].astimezone(timeutil.KST)  # DB의 세계 표준시를 한국 시간으로
    end = f"{a['ended_at'].astimezone(timeutil.KST):%H:%M}" if a["ended_at"] else "?"
    text = f"- {start:%m-%d %H:%M}~{end} {a['place']}에서 {a['action']}"
    if a["status"] == "stopped":
        text += " (하다가 멈춤)"
    elif a["status"] == "doing":
        text += " (끝난 기록 없음)"
    if a["said"]:
        text += f' / 한 말: "{a["said"]}"'
    if a["thought"]:
        if a["page"]:
            text += f" / [읽음] {a['book']} {a['page']}부분"
        elif a["facts"]:
            text += f" / [기억] {' / '.join(a['facts'])}"
        text += f" / 든 생각: {a['thought']}"
    return text