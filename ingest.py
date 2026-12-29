import hashlib
import os
from pathlib import Path

import psycopg
import requests

import documents
import readers
from chunking import chunk_by_length
from database import connect
from embedding import embed_document
from migrate import migrate

INDEX_VERSION = 2  # 처리 방식 버전. 읽개, 자르는 법, 임베딩 모델이나 모양을 바꾸면 올림 → 모든 문서를 다시 처리


# library를 훑어 모든 파일을 모음 → ({상대 경로: 실제 경로}, 훑다가 난 오류 목록)
# rglob 대신 os.walk: rglob은 없는 폴더와 권한 오류를 말없이 넘겨 "파일이 없다"로 착각하게 함
def scan(library):
    files, errors = {}, []
    for folder, _, names in os.walk(library, onerror=errors.append):
        for name in names:
            path = Path(folder) / name
            if not name.startswith(("~$", ".")):  # Office 임시 파일과 점으로 시작하는 파일만 뺌
                files[path.relative_to(library).as_posix()] = path  # 경로는 / 로 (V7 약속)
    return files, errors


# 파일 하나를 처리하고 결과를 글로 돌려줌. old: DB에 있던 같은 경로의 문서 (없으면 None)
def ingest_one(rel, path, old, tika_on):
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if old and old["file_hash"] == file_hash and old["index_version"] == INDEX_VERSION:
        if old["deleted_at"] is None:
            return "그대로"
        documents.restore(old["id"])  # 숨겼던 문서가 내용 그대로 돌아옴
        return "복원"

    if not tika_on and readers.needs_tika(path):
        return "건너뜀"
    chunks = chunk_by_length(readers.read(path))
    if not chunks:  # 그림, zip, 스캔 pdf 등. 새 것은 넣지 않고, 있던 것은 옛 조각 유지
        return "글자 없음"
    vectors = [embed_document(documents.format_chunk(rel, place, text)) for place, text in chunks]
    documents.save(rel, path.stem, file_hash, INDEX_VERSION, chunks, vectors, old)
    return "새로 넣음" if old is None else "다시 처리"


# library에서 빠진 문서를 숨김. 훑기를 믿을 수 있을 때만
def hide_missing(files, errors, saved):
    gone = {rel: doc["id"] for rel, doc in saved.items()
            if rel not in files and doc["deleted_at"] is None}
    if not gone:
        return
    if errors:
        print(f"library를 다 훑지 못해 숨기기를 건너뛰어요: {errors[0]}")
    elif not files:
        print(f"찾은 파일이 0개라 숨기기를 건너뛰어요 (숨길 뻔한 문서 {len(gone)}개). library 위치를 확인하세요.")
    else:
        documents.hide(gone.values())
        print(f"  숨김: {', '.join(gone)}")


def main():
    db = connect()
    if db is None:
        return
    migrate(db)
    documents.init(db)

    library = documents.library_dir()
    files, errors = scan(library)  # 처리 전에 다 훑음 = 발견한 파일 목록 (GPT의 seen_paths)
    saved = documents.library_documents()
    print(f"library: {library} (파일 {len(files)}개)")

    tika_on = readers.tika_alive()
    if not tika_on:
        print("Tika에 연결할 수 없어 md만 처리해요. SSH 터널을 확인하세요.")
    skipped = 0  # Tika가 꺼져서 건너뛴 파일 수

    for rel, path in sorted(files.items()):
        old = saved.get(rel)
        keep = ", 옛 내용 유지" if old and old["deleted_at"] is None else ""
        try:
            result = ingest_one(rel, path, old, tika_on)
        except psycopg.OperationalError as e:  # DB 연결이 끊기면 다음 파일도 못 넣으니 멈춤
            print(f"DB 연결이 끊겨 멈춰요: {e}")
            return
        except Exception as e:  # 이 파일만 실패 (읽기, 임베딩 등). 옛 조각은 트랜잭션 덕분에 그대로
            result = f"실패{keep} ({type(e).__name__}: {e})"
            if tika_on and isinstance(e, requests.ConnectionError):  # Tika가 도중에 꺼졌는지 다시 확인
                tika_on = readers.tika_alive()
                if not tika_on:
                    print("Tika 연결이 끊겼어요. 남은 파일은 md만 처리해요.")
        if result == "건너뜀":
            skipped += 1
            continue
        if result == "글자 없음":
            result += keep
        print(f"  {result}: {rel}")

    if skipped:
        print(f"Tika 꺼짐, {skipped}개 건너뜀 (이미 넣은 문서는 옛 내용 유지)")

    hide_missing(files, errors, saved)


if __name__ == "__main__":
    main()