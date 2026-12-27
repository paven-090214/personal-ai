import psycopg

from datetime import datetime, timedelta
from psycopg.rows import dict_row

import timeutil

# chat.py, life.py가 init()으로 연결을 넣어 줌
DB = None

# 케이에게 보여 줄 일정의 칸들 (describe가 쓰는 것)
COLUMNS = "id, day, start_time, title, note"

def init(db):
    global DB
    DB = db

    
# 모델이 쓴 날짜와 시각 글을 DB에 넣을 값으로 바꿈. 모양이 틀리면 ValueError
def parse(day, start_time=""):
    d = datetime.strptime(day, "%Y-%m-%d").date()
    t = datetime.strptime(start_time, "%H:%M").time() if start_time else None  # 시각을 모르면 None
    return d, t


# 일정 하나를 한 줄로: "[3] 2027-01-05 (화) 15:00 치과 / 스케일링"
def describe(s):
    d = s["day"]
    text = f"[{s['id']}] {d:%Y-%m-%d} ({timeutil.WEEKDAYS[d.weekday()]}) "
    text += f"{s['start_time']:%H:%M} " if s["start_time"] else "(시각 모름) "
    text += s["title"]
    if s["note"]:
        text += f" / {s['note']}"
    return text


# start부터 end까지(end 날도 포함)의 일정을 날짜, 시각 순서로. 불러오지 못하면 None (일정이 없으면 [])
def between(start, end):
    if DB is None:
        return None
    try:
        return DB.cursor(row_factory=dict_row).execute(
            "SELECT " + COLUMNS + " FROM schedules "
            "WHERE deleted_at IS NULL AND day BETWEEN %s AND %s "
            "ORDER BY day, start_time NULLS FIRST, id",  # 시각이 없는 일정을 그날 맨 앞에
            (start, end),
        ).fetchall()
    except psycopg.OperationalError:
        return None


# 오늘부터 days일 동안의 일정 (프롬프트의 '다가오는 일정')
def upcoming(days=7):
    today = timeutil.now().date()
    return between(today, today + timedelta(days=days - 1))


# 일정을 저장하고 (결과 글, 정말 바뀌었는지)를 돌려줌. 지난 날짜는 저장하지 않음
def add(day, title, start_time="", note=""):
    try:
        d, t = parse(day, start_time)
    except ValueError:
        return "오류: 날짜는 2026-12-21, 시각은 15:00처럼 써야 함", False
    if d < timeutil.now().date():
        return "저장하지 않음: 오늘보다 지난 날짜임. 날짜(특히 연도)를 다시 확인해야 함", False
    if DB is None:
        return "실패: DB에 연결되지 않았음", False
    try:
        cur = DB.cursor(row_factory=dict_row)
        same = cur.execute(
            "SELECT " + COLUMNS + " FROM schedules "
            "WHERE day = %s AND start_time IS NOT DISTINCT FROM %s AND title = %s "
            "AND deleted_at IS NULL",
            (d, t, title),
        ).fetchone()
        if same:
            return "이미 있음: " + describe(same), False
        row = cur.execute(
            "INSERT INTO schedules (day, start_time, title, note) "
            "VALUES (%s, %s, %s, %s) RETURNING " + COLUMNS,
            (d, t, title, note or None),
        ).fetchone()
    except psycopg.OperationalError:
        return "실패: DB 연결이 끊겨서 저장하지 못했음", False
    return "저장했음: " + describe(row), True


# 취소할 일정 찾기: 그 번호의 일정을 (번호, 한 줄 글)로. 없거나 실패하면 (None, 까닭). DB는 바꾸지 않음
def find_to_cancel(schedule_id):
    if DB is None:
        return None, "실패: DB에 연결되지 않았음"
    try:
        row = DB.cursor(row_factory=dict_row).execute(
            "SELECT " + COLUMNS + " FROM schedules "
            "WHERE id = %s AND deleted_at IS NULL",
            (schedule_id,),
        ).fetchone()
    except psycopg.OperationalError:
        return None, "실패: DB 연결이 끊겨서 일정을 찾지 못했음"
    if row is None:
        return None, "취소할 일정이 없음: 그 번호의 일정이 없거나 이미 취소됨"
    return row["id"], describe(row)



# 번호로 일정을 취소(숨김)하고 (결과 글, 정말 바뀌었는지)를 돌려줌
def cancel(schedule_id):
    if DB is None:
        return "실패: DB에 연결되지 않았음", False
    try:
        row = DB.cursor(row_factory=dict_row).execute(
            "UPDATE schedules SET deleted_at = now() "
            "WHERE id = %s AND deleted_at IS NULL RETURNING " + COLUMNS,
            (schedule_id,),
        ).fetchone()
    except psycopg.OperationalError:
        return "실패: DB 연결이 끊겨서 취소하지 못했음", False
    if row is None:
        return "취소할 일정이 없음: 그 번호의 일정이 없거나 이미 취소됨", False
    return "취소했음: " + describe(row), True