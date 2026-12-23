from psycopg.rows import dict_row

DB = None  # ingest.py, chat.py, life.py가 init()으로 연결을 넣어 줌


def init(db):
    global DB
    DB = db


# 모든 문서 (숨긴 것도). ingest가 폴더와 비교할 때 씀: {경로: 문서}
def all_documents():
    rows = DB.cursor(row_factory=dict_row).execute(
        "SELECT id, path, title, file_hash, index_version, revision, deleted_at FROM documents"
    ).fetchall()
    return {row["path"]: row for row in rows}


# 문서와 조각을 한 번에 저장. old가 있으면 그 문서를 새 조각으로 바꿈
# chunks: [(위치, 본문), ...], vectors: 조각마다 임베딩 (순서가 같아야 함)
# 트랜잭션: 중간에 실패하면 모두 취소되어 옛 문서와 조각이 그대로 남음
def save(path, title, file_hash, index_version, chunks, vectors, old=None):
    with DB.transaction():
        if old is None:
            document_id = DB.execute(
                "INSERT INTO documents (path, title, file_hash, index_version) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (path, title, file_hash, index_version),
            ).fetchone()[0]
        else:
            document_id = old["id"]
            DB.execute(
                "UPDATE documents SET title = %s, file_hash = %s, index_version = %s, "
                "revision = revision + 1, updated_at = now(), deleted_at = NULL "
                "WHERE id = %s",
                (title, file_hash, index_version, document_id),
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