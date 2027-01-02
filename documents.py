import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

BASE = Path(__file__).resolve().parent  # 프로젝트 폴더
DB = None  # ingest.py, chat.py, life.py가 init()으로 연결을 넣어 줌
PAGE_DOCS = 20  # 책장 목록 한 쪽에 보여 줄 문서 수


def init(db):
    global DB
    DB = db


# library 폴더 위치: .env의 LIBRARY_DIR, 없거나 비어 있으면 프로젝트 폴더 안 library
# ingest는 여기를 훑고, search_code는 여기를 뺌
def library_dir():
    load_dotenv(BASE / ".env")  # connect()가 불렀는지와 상관없이 여기서 직접 불러 둠
    return Path(os.getenv("LIBRARY_DIR") or BASE / "library")


# 조각을 글로: [경로 > 위치] 본문. 임베딩할 때(ingest)와 모델에게 보여 줄 때(docs_search) 같은 모양
def format_chunk(path, location, content):
    source = f"{path} > {location}" if location else path  # 위치가 없으면 경로만
    return f"[{source}] {content}"


# 조각 dict를 글로 (낱말 셀 때, 모델에게 보여 줄 때)
def chunk_text(chunk):
    return format_chunk(chunk["path"], chunk["location"], chunk["content"])


# 같은 조각인지 구별하는 번호표. dict는 사전의 키로 못 써서 튜플로
def chunk_key(chunk):
    return chunk["document_id"], chunk["revision"], chunk["chunk_index"]


# library에서 온 모든 문서 (숨긴 것도). ingest가 폴더와 비교할 때 씀: {경로: 문서}
# 기기에서 넣은 문서는 library 폴더에 없으므로, 여기에 섞이면 ingest가 숨겨 버림
def library_documents():
    rows = DB.cursor(row_factory=dict_row).execute(
        "SELECT id, path, title, file_hash, index_version, revision, deleted_at FROM documents "
        "WHERE source = 'library'"
    ).fetchall()
    return {row["path"]: row for row in rows}


# 출처가 같은 문서 하나 (숨긴 것도). 없으면 None. device_id가 None이면 library 문서라 path로 찾음
def find_source(path, device_id, source_path):
    if device_id is None:
        where, values = "source = 'library' AND path = %s", (path,)
    else:
        where, values = "source = 'device' AND device_id = %s AND source_path = %s", (device_id, source_path)
    return DB.cursor(row_factory=dict_row).execute(
        f"SELECT id, path, file_hash, index_version, deleted_at FROM documents WHERE {where}", values
    ).fetchone()


# 번호로 문서 하나 (숨긴 것도). 없으면 None
def find(document_id):
    return DB.cursor(row_factory=dict_row).execute(
        "SELECT id, path, device_id, source_path, deleted_at FROM documents WHERE id = %s", (document_id,)
    ).fetchone()


# 책장 목록의 한 쪽 → {"total": 모두 몇 개, "docs": [문서, ...]}, 최근에 넣거나 다시 처리한 순. 실패하면 None
# names: 찾을 이름들. 하나만 맞아도 나옴. 이름 하나는 낱말 목록이고, 그 낱말은 path에 모두 들어 있어야 함
#        예: [["운영체제", "과제"], ["os"]] → (운영체제와 과제가 모두 있음) 또는 (os가 있음). 비어 있으면 모든 문서
#        낱말은 files.simplify로 다듬은 것을 받음
# page: 몇 쪽인지 (1부터) / hidden: True면 뺀 문서만 (아직 케이의 도구는 쓰지 않음)
def list_page(names, page=1, hidden=False):
    if DB is None:
        return None
    # 이름마다 조건 하나: 낱말 중 path에 없는 것(strpos가 0)이 하나도 없음. path도 files.simplify처럼 다듬어서 견줌
    matches = [f"""NOT EXISTS (SELECT 1 FROM unnest(%(name{i})s::text[]) AS word
                               WHERE strpos(replace(lower(normalize(path)), ' ', ''), word) = 0)"""
               for i in range(len(names))]
    where = f"deleted_at IS {'NOT NULL' if hidden else 'NULL'} AND ({' OR '.join(matches) or 'TRUE'})"
    values = {f"name{i}": words for i, words in enumerate(names)}
    values.update(limit=PAGE_DOCS, skip=(page - 1) * PAGE_DOCS)
    try:
        total = DB.execute(f"SELECT count(*) FROM documents WHERE {where}", values).fetchone()[0]
        docs = DB.cursor(row_factory=dict_row).execute(
            f"""
            SELECT id, path, source, device_id, revision, updated_at
            FROM documents
            WHERE {where}
            ORDER BY updated_at DESC, id DESC
            LIMIT %(limit)s OFFSET %(skip)s
            """,
            values,
        ).fetchall()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None
    return {"total": total, "docs": docs}


# 내용이 똑같은 문서 하나 (숨긴 것은 뺌). 없으면 None
def find_same(file_hash):
    return DB.cursor(row_factory=dict_row).execute(
        "SELECT id, path, device_id, source_path FROM documents "
        "WHERE file_hash = %s AND deleted_at IS NULL ORDER BY id LIMIT 1",
        (file_hash,),
    ).fetchone()


# 문서와 조각을 한 번에 저장. old가 있으면 그 문서를 새 조각으로 바꿈
# chunks: [(위치, 본문), ...], vectors: 조각마다 임베딩 (순서가 같아야 함)
# 트랜잭션: 중간에 실패하면 모두 취소되어 옛 문서와 조각이 그대로 남음
# device_id, source_path: 기기에서 넣은 문서면 원본이 있는 기기와 전체 경로. library 문서면 둘 다 None
def save(path, title, file_hash, index_version, chunks, vectors, old=None, device_id=None, source_path=None):
    with DB.transaction():
        if old is None:
            document_id = DB.execute(
                "INSERT INTO documents (path, title, file_hash, index_version, source, device_id, source_path) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (path, title, file_hash, index_version, "device" if device_id else "library", device_id, source_path),
            ).fetchone()[0]
        else:
            document_id = old["id"]
            DB.execute(
                "UPDATE documents SET path = %s, title = %s, file_hash = %s, index_version = %s, source_path = %s, "
                "revision = revision + 1, updated_at = now(), deleted_at = NULL "
                "WHERE id = %s",
                (path, title, file_hash, index_version, source_path, document_id),
            )
            DB.execute("DELETE FROM doc_chunks WHERE document_id = %s", (document_id,))

        DB.cursor().executemany(
            "INSERT INTO doc_chunks (document_id, chunk_index, location, content, embedding) "
            "VALUES (%s, %s, %s, %s, %s::vector)",
            [(document_id, i, place, text, str(vector))
             for i, ((place, text), vector) in enumerate(zip(chunks, vectors, strict=True))],
        )
    return document_id


# 숨긴 문서를 다시 보이게 (폴더에 다시 들어왔고 내용은 그대로일 때)
def restore(document_id):
    DB.execute("UPDATE documents SET deleted_at = NULL WHERE id = %s", (document_id,))


# 폴더에서 빠진 문서들을 숨김 (이미 숨긴 것은 그대로)
def hide(document_ids):
    DB.execute(
        "UPDATE documents SET deleted_at = now() WHERE id = ANY(%s) AND deleted_at IS NULL",
        (list(document_ids),),
    )


# 기기에서 넣은 문서 하나를 책장에서 뺌 (숨김) → 정말 뺐으면 True
# 조각과 임베딩은 남김. library 문서와 이미 뺀 문서는 WHERE에서 걸러져 바뀌는 줄이 0개
def remove(document_id):
    changed = DB.execute(
        "UPDATE documents SET deleted_at = now() WHERE id = %s AND source = 'device' AND deleted_at IS NULL",
        (document_id,),
    ).rowcount
    return changed == 1

# 책장의 지문을 만드는 SQL. 보이고 조각이 있는 문서의 "번호:판"을 이어 붙여 md5로 줄임 (예: "1:2,3:1,10:4" → 32글자)
# 문서를 추가, 수정, 숨김, 복원하면 달라짐. 규칙이 어긋나지 않게 search와 all_chunks가 이것을 같이 씀
FINGERPRINT = """
    (SELECT md5(string_agg(d.id || ':' || d.revision, ',' ORDER BY d.id))
     FROM documents d
     WHERE d.deleted_at IS NULL
       AND EXISTS (SELECT 1 FROM doc_chunks c WHERE c.document_id = d.id))
"""


# 줄마다 붙어 온 지문을 떼어 냄 → (조각들, 지문). 조각이 없으면 지문도 없음: ([], None)
def split_fingerprint(rows):
    fingerprint = rows[0]["fingerprint"] if rows else None
    for row in rows:
        del row["fingerprint"]
    return rows, fingerprint


# 질문과 비슷한 조각 k개 (숨긴 문서는 뺌), 점수 높은 순 → (조각들, 지문). 실패하면 (None, None)
# 점수 = 1 - 코사인 거리(<=>) = 코사인 유사도. 기준 점수로 거르는 건 docs_search가 함
def search(query_vector, k=3):
    if DB is None:
        return None, None
    q = str(query_vector)  # DB에 넘기려고 문자열로
    try:
        rows = DB.cursor(row_factory=dict_row).execute(
            f"""
            SELECT 1 - (c.embedding <=> %(q)s::vector) AS score,
                   d.id AS document_id, d.revision, c.chunk_index, d.path, d.source, c.location, c.content,
                   {FINGERPRINT} AS fingerprint
            FROM doc_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.deleted_at IS NULL
            ORDER BY c.embedding <=> %(q)s::vector
            LIMIT %(k)s
            """,
            {"q": q, "k": k},
        ).fetchall()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None, None
    return split_fingerprint(rows)


# 숨기지 않은 모든 조각 (키워드 색인용) → (조각들, 지문). 실패하면 (None, None)
def all_chunks():
    if DB is None:
        return None, None
    try:
        rows = DB.cursor(row_factory=dict_row).execute(
            f"""
            SELECT d.id AS document_id, d.revision, c.chunk_index, d.path, d.source, c.location, c.content,
                   {FINGERPRINT} AS fingerprint
            FROM doc_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.deleted_at IS NULL
            ORDER BY d.path, c.chunk_index
            """
        ).fetchall()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None, None
    return split_fingerprint(rows)



# life가 읽을 수 있는 문서: library에서 왔고, 숨기지 않았고, 조각이 있는 것 (경로 순). 실패하면 None (없으면 [])
# 기기에서 넣은 문서는 선생님의 개인 파일일 수 있어서, 혼자 지내는 케이에게는 주지 않음
def readable():
    if DB is None:
        return None
    try:
        return DB.cursor(row_factory=dict_row).execute(
            """
            SELECT d.id, d.path, d.title, d.revision, count(*) AS parts
            FROM documents d
            JOIN doc_chunks c ON c.document_id = d.id
            WHERE d.deleted_at IS NULL AND d.source = 'library'
            GROUP BY d.id
            ORDER BY d.path
            """
        ).fetchall()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None


# 문서의 조각 하나 {location, content}. chunk_index는 0부터
# 그사이 문서가 바뀌었거나(revision), 숨겼거나, 그 번호가 없거나, 실패하면 None → 읽지 않고 넘어감
def read_chunk(document_id, revision, chunk_index):
    if DB is None:
        return None
    try:
        return DB.cursor(row_factory=dict_row).execute(
            """
            SELECT c.location, c.content
            FROM doc_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.id = %s AND d.revision = %s AND d.deleted_at IS NULL AND c.chunk_index = %s
            """,
            (document_id, revision, chunk_index),
        ).fetchone()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None


# 문서 하나의 모든 조각 [{path, revision, location, content}, ...], 순서대로. 숨겼거나 없는 문서면 [], 실패하면 None
def load(document_id):
    if DB is None:
        return None
    try:
        return DB.cursor(row_factory=dict_row).execute(
            """
            SELECT d.path, d.revision, c.location, c.content
            FROM doc_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.id = %s AND d.deleted_at IS NULL
            ORDER BY c.chunk_index
            """,
            (document_id,),
        ).fetchall()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None


# 찾은 조각들의 앞뒤 1개씩을 한 번에 읽음 → [조각, ...]. 실패하면 None (이웃이 없으면 [])
# 같은 문서, 같은 위치(쪽, 제목)의 조각만. 그사이 문서가 바뀌었거나(revision) 숨겼으면 안 나옴
def neighbors(chunks):
    # README(문서 번호 None)와 위치가 빈 조각은 넓히지 않음
    targets = [chunk for chunk in chunks
               if chunk["document_id"] is not None and chunk["location"]]
    if not targets:
        return []
    if DB is None:
        return None
    try:
        return DB.cursor(row_factory=dict_row).execute(
            """
            SELECT DISTINCT d.id AS document_id, d.revision, c.chunk_index, d.path, c.location, c.content
            FROM unnest(%s::int[], %s::int[], %s::int[], %s::text[])
                 AS found(document_id, revision, chunk_index, location)
            JOIN documents d ON d.id = found.document_id AND d.revision = found.revision
            JOIN doc_chunks c ON c.document_id = d.id
                             AND c.location = found.location
                             AND c.chunk_index IN (found.chunk_index - 1, found.chunk_index + 1)
            WHERE d.deleted_at IS NULL
            ORDER BY document_id, chunk_index
            """,
            (
                [chunk["document_id"] for chunk in targets],
                [chunk["revision"] for chunk in targets],
                [chunk["chunk_index"] for chunk in targets],
                [chunk["location"] for chunk in targets],
            ),
        ).fetchall()
    except psycopg.OperationalError:
        print("  [문서 DB 연결 끊김] SSH 터널을 확인하세요.")
        return None