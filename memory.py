import psycopg

from embedding import embed_document

DB = None  # chat.py가 init()으로 연결을 넣어 줌


def init(db):
    global DB
    DB = db


# 기억 DB를 쓸 수 있는지. 끊김이 감지되면 closed도 True (감지 안 된 끊김은 쓸 때 OperationalError)
def available():
    return DB is not None and not DB.closed

    
# 질문과 비슷한 기억 k개. 실패하면 None (기억이 없으면 [])
def search_memory(vector, k=3):
    if DB is None:
        return None
    q = str(vector)  # DB에 넘기려고 문자열로 변경
    try:
        return DB.execute(
            """
            SELECT id, content, 1 - (embedding <=> %s::vector) AS score, created_at
            FROM memories
            WHERE deleted_at IS NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (q, q, k),
        ).fetchall()
    except psycopg.OperationalError:
        print("  [기억 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None


# 항상 보여 줄 기억 (프로필). 실패하면 None
def get_profile():
    if DB is None:
        return None
    try:
        return DB.execute(
            "SELECT id, content, created_at FROM memories "
            "WHERE pinned AND deleted_at IS NULL "
            "ORDER BY id"
        ).fetchall()
    except psycopg.OperationalError:
        print("  [기억 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None


# 대화에 넣을 기억: 프로필 + 질문과 비슷한 기억 k개. 실패하면 None (기억이 없으면 [])
def recall(query_vector, k=10):
    profile = get_profile()
    if profile is None:
        return None  # 프로필부터 실패하면 검색도 안 함
    pinned_ids = {memory_id for memory_id, content, created_at in profile}
    found = search_memory(query_vector, k=k + len(profile))
    if found is None:
        return None

    facts = [(content, created_at) for memory_id, content, created_at in profile]
    others = [(content, created_at) for memory_id, content, score, created_at in found
              if memory_id not in pinned_ids]  # 프로필과 겹치면 뺌
    return facts + others[:k]


def format_fact(content, created_at):
    if created_at is None:
        return f"- (날짜 모름) {content}"
    return f"- ({created_at.astimezone():%Y-%m-%d %H:%M}) {content}"


# 케이가 혼자 떠올릴 기억: 무작위로 k개. exclude에 있는 기억은 뺌. 실패하면 None (기억이 없으면 [])
def random_memories(k=3, exclude=()):
    if DB is None:
        return None
    try:
        return DB.execute(
            "SELECT id, content, created_at FROM memories "
            "WHERE deleted_at IS NULL "
            "AND id <> ALL(%s::int[]) " # exclude에 있는 기억은 뺌
            "ORDER BY random() "
            "LIMIT %s",
            (list(exclude), k),
        ).fetchall()
    except psycopg.OperationalError:
        return None


# 기억을 저장하고 (결과 글, 정말 바뀌었는지)를 돌려줌
def remember(fact):
    try:
        row = DB.execute(
            "INSERT INTO memories (content, embedding) VALUES (%s, %s::vector) "
            "ON CONFLICT (content) WHERE deleted_at IS NULL "
            "DO UPDATE SET created_at = now() "
            "RETURNING (xmax = 0) AS inserted",
            (fact, str(embed_document(fact))),
        ).fetchone()
    except psycopg.OperationalError:
        return "실패: 기억 DB 연결이 끊겨서 저장하지 못했음", False
    if row[0]:
        return "저장했음", True
    return "이미 있음: 같은 기억이 있어서 시각만 지금으로 바꿨음", False


# 지울 기억 찾기: 가장 비슷한 기억 하나의 (번호, 내용). 지울 것이 없거나 실패하면 (None, 까닭). DB는 바꾸지 않음
def find_to_forget(fact):
    results = search_memory(embed_document(fact), k=1)
    if results is None:  # None을 먼저 봄: None과 []는 둘 다 not이 참이라 순서가 바뀌면 실패가 "없음"이 됨
        return None, "실패: 기억 DB에 연결할 수 없어서 찾지 못했음"
    if not results:
        return None, "지울 기억이 없음"
    memory_id, target, score, _ = results[0] # _ : "이 값은 받긴 하지만 쓰지 않는다"는 파이썬의 관례
    print(f"  [삭제 점수] {score:.3f}")  # 확인용
    if score < 0.8:
        return None, "지울 기억이 없음: 비슷한 기억이 없음"
    return memory_id, target


# 번호로 기억 하나를 숨기고 (결과 글, 정말 바뀌었는지)를 돌려줌. 다시 찾지 않으므로 다른 기억이 지워지지 않음
def hide(memory_id):
    try:
        row = DB.execute(
            "UPDATE memories SET deleted_at = now() "
            "WHERE id = %s AND deleted_at IS NULL "
            "RETURNING content",
            (memory_id,),
        ).fetchone()
    except psycopg.OperationalError:
        return "실패: 기억 DB 연결이 끊겨서 지우지 못했음", False
    if row is None:
        return "지울 기억이 없음: 이미 지워진 기억임", False
    return "삭제했음: " + row[0], True


# 되살릴 기억 찾기: 숨긴 기억 중 가장 비슷한 하나의 (번호, 내용). 없거나 실패하면 (None, 까닭). DB는 바꾸지 않음
def find_to_restore(fact):
    if DB is None:
        return None, "실패: 기억 DB에 연결할 수 없어서 찾지 못했음"
    q = str(embed_document(fact))
    try:
        row = DB.execute(
            """
            SELECT id, content, 1 - (embedding <=> %s::vector) AS score
            FROM memories
            WHERE deleted_at IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT 1
            """,
            (q, q),
        ).fetchone()
    except psycopg.OperationalError:
        return None, "실패: 기억 DB에 연결할 수 없어서 찾지 못했음"
    if row is None:
        return None, "복구할 기억이 없음: 지운 기억이 하나도 없음"
    memory_id, target, score = row
    print(f"  [복구 점수] {score:.3f}")  # 확인용
    if score < 0.8:
        return None, "복구할 기억이 없음: 지운 기억 중에 비슷한 것이 없음"
    return memory_id, target


# 번호로 숨긴 기억 하나를 다시 보이게 하고 (결과 글, 정말 바뀌었는지)를 돌려줌
def unhide(memory_id):
    try:
        row = DB.execute(
            "UPDATE memories SET deleted_at = NULL "
            "WHERE id = %s AND deleted_at IS NOT NULL "
            "RETURNING content",
            (memory_id,),
        ).fetchone()
    # 숨김 문장과 같은 문장이 이미 존재하는 경우 발생하는 예외
    except psycopg.errors.UniqueViolation:
        return "복구하지 않음: 같은 기억이 이미 보이는 상태로 있음", False
    except psycopg.OperationalError:
        return "실패: 기억 DB 연결이 끊겨서 복구하지 못했음", False
    if row is None:
        return "복구할 기억이 없음: 이미 되살린 기억임", False
    return "복구했음: " + row[0], True