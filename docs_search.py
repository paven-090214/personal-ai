import os
import re
import time
from pathlib import Path

import documents
import files
import readers
from chunking import chunk_by_length
from embedding import embed_document, top_k_search
from keyword_search import build_keyword_index, search_keywords, split_words

BASE = Path(__file__).parent  # C:\AI, 케이가 볼 수 있는 범위
DOCS = BASE / "docs"  # 작업 메모 폴더
DOCS_FILES = {"design.md"}  # 그중 search_code가 볼 것. 할 일, 옛 기록, 받은 의견은 지금 사실처럼 말할 수 있어 뺌
CODE_LINES = 10  # search_code가 한 번에 보여 줄 줄 수
LINE_CHARS = 300  # 그 한 줄에서 보여 줄 글자 수. 10줄이면 약 3,000자로 파일을 한 번 읽는 양(files.READ_CHARS)과 같음
README = "README.md"  # 케이 자신에 대한 설명. library에 넣지 않고 메모리에서 찾음
README_INDEX = []  # init()이 채움
README_KEYWORDS = build_keyword_index([])  # init()이 채움. 책장을 못 읽을 때 쓰는 README만의 키워드 색인
KEYWORD_INDEX = build_keyword_index([])  # init()이 채움
SHELF_FINGERPRINT = None  # KEYWORD_INDEX를 만들 때의 책장 지문
CANDIDATES = 50  # 합치기 전에 검색마다 가져올 조각 수
THRESHOLD = 0.3  # 이보다 낮으면 관계없는 문서로 봄 (README, 책장 모두)
RRF_K = 60  # 등수로 합칠 때 더하는 수. 클수록 1등과 2등의 차이가 작아짐
ENGLISH = re.compile(r"[a-z_][a-z0-9_]+")  # 두 글자 이상 영어 낱말 (kpl, rctime). 숫자로 시작하면 뺌


# 시작할 때 README를 임베딩하고, README와 책장 조각으로 키워드 색인을 만듦
# 책장 조각을 DB에서 읽으므로 documents.init(db) 다음에 불러야 함
def init():
    global README_INDEX, README_KEYWORDS, KEYWORD_INDEX, SHELF_FINGERPRINT
    chunks = [{"document_id": None, "revision": None, "chunk_index": i,
               "path": README, "location": place, "content": text}
              for i, (place, text) in enumerate(chunk_by_length(readers.read(BASE / README)))]
    README_INDEX = [(chunk, embed_document(documents.chunk_text(chunk))) for chunk in chunks]
    README_KEYWORDS = build_keyword_index(chunks)
    KEYWORD_INDEX, SHELF_FINGERPRINT = README_KEYWORDS, None  # 책장을 읽기 전에는 README만
    refresh_keyword_index()


# 책장 조각을 다시 읽어 키워드 색인을 새로 만듦 → 성공 여부
# 다 만든 뒤 색인과 지문을 함께 바꿈. 실패하면 둘 다 옛것 그대로라 다음 질문에서 다시 시도함
def refresh_keyword_index():
    global KEYWORD_INDEX, SHELF_FINGERPRINT
    start = time.perf_counter()
    shelf, fingerprint = documents.all_chunks()
    if shelf is None:
        return False
    readme = [chunk for chunk, vector in README_INDEX]
    index = build_keyword_index(readme + shelf)
    KEYWORD_INDEX, SHELF_FINGERPRINT = index, fingerprint
    print(f"  [색인] 새로 만듦 (조각 {len(readme) + len(shelf)}개, {(time.perf_counter() - start) * 1000:.0f}ms)")
    return True



# 여러 검색 결과를 등수로 합침 (RRF) → [(합친 점수, 조각)], 점수 높은 순
def merge_by_rank(*result_lists):
    scores = {}  # {번호표: 합친 점수}
    chunks = {}  # {번호표: 조각}
    for results in result_lists:
        for rank, (score, chunk) in enumerate(results, start=1):
            key = documents.chunk_key(chunk)
            chunks[key] = chunk
            scores[key] = scores.get(key, 0) + 1 / (RRF_K + rank)  # 양쪽에 있으면 두 번 더해짐
    merged = [(score, chunks[key]) for key, score in scores.items()]
    merged.sort(key=lambda result: result[0], reverse=True)
    return merged


# 관계있는 조각만 남김: 벡터 점수가 기준 이상이거나, 질문의 영어 낱말이 그대로 있는 것
def filter_related(query, merged, vector_results):
    close = {documents.chunk_key(chunk) for score, chunk in vector_results if score >= THRESHOLD}
    names = {word for word in split_words(query) if ENGLISH.fullmatch(word)}
    return [(score, chunk) for score, chunk in merged
            if documents.chunk_key(chunk) in close
            or names & set(split_words(documents.chunk_text(chunk)))]


# 찾은 조각마다 그 문서의 의미 점수(similarity)를 붙임. 한 문서에서 여러 조각을 찾았으면 가장 높은 점수
# 키워드로만 찾아서 의미 점수를 모르면 0. 키워드 색인의 조각은 여러 질문이 함께 쓰므로, 고치지 않고 새 dict를 만듦
def add_similarity(results, vector_results):
    scores = {documents.chunk_key(chunk): score for score, chunk in vector_results}
    best = {}  # {문서 번호: 가장 높은 의미 점수}
    for _, chunk in results:
        document_id = chunk["document_id"]
        best[document_id] = max(best.get(document_id, 0), scores.get(documents.chunk_key(chunk), 0))
    return [(score, {**chunk, "similarity": best[chunk["document_id"]]}) for score, chunk in results]


# README와 책장 문서에서 관계있는 조각 k개 → ([(합친 점수, 조각)], 책장 검색 성공 여부)
# 벡터와 키워드로 따로 찾아 등수로 합침. 책장이나 색인용 조각을 못 읽으면 README에서만 찾음
def search_docs(query, query_vector, k=3):
    vector_results = top_k_search(query_vector, README_INDEX, k=CANDIDATES, threshold=None)
    rows, fingerprint = documents.search(query_vector, k=CANDIDATES)
    if rows is not None and fingerprint != SHELF_FINGERPRINT:  # 책장이 바뀜 (추가, 수정, 숨김, 복원)
        if not refresh_keyword_index():
            rows = None  # 색인이 옛것이라 새 조각과 섞이지 않게, 책장을 못 읽은 것으로 봄
    if rows is not None:
        vector_results += [(row.pop("score"), row) for row in rows]
    vector_results.sort(key=lambda result: result[0], reverse=True)  # README와 책장을 점수 높은 순으로
    vector_results = vector_results[:CANDIDATES]

    keyword_index = README_KEYWORDS if rows is None else KEYWORD_INDEX
    keyword_results = search_keywords(query, keyword_index, k=CANDIDATES)
    merged = merge_by_rank(vector_results, keyword_results)
    found = filter_related(query, merged, vector_results)[:k]
    return add_similarity(found, vector_results), rows is not None


# 찾은 조각에 같은 쪽의 앞뒤 조각을 이어 붙임 → [(점수, 넓힌 조각)], 등수 순서 그대로
# 겹치는 조각은 앞 등수에만 넣음. 이웃을 못 읽으면(DB 실패) 찾은 조각만 돌려줌
def widen(results):
    near = {documents.chunk_key(chunk): chunk
            for chunk in documents.neighbors([chunk for score, chunk in results]) or []}
    used = set()  # 이미 넣은 조각의 번호표
    widened = []
    for score, chunk in results:
        document_id, revision, index = documents.chunk_key(chunk)
        before = near.get((document_id, revision, index - 1))
        after = near.get((document_id, revision, index + 1))
        parts = [part for part in (before, chunk, after)
                 if part and part["location"] == chunk["location"]
                 and documents.chunk_key(part) not in used]
        used.update(documents.chunk_key(part) for part in parts)
        if parts:  # 앞 등수에 모두 들어갔으면 비어 있음
            content = "\n".join(part["content"] for part in parts)
            shown = [part["chunk_index"] for part in parts]  # 실제로 넣은 조각 번호들
            widened.append((score, {**chunk, "content": content, "shown": shown}))
    return widened


# 책장 문서마다 이어 읽을 곳 → [{"document_id", "revision", "path", "location", "next"}], 등수 순서 그대로. README는 뺌
# 한 문서에서 여러 곳을 찾았으면 등수가 가장 높은 곳의 뒤부터. 이미 보여 준 조각은 건너뜀
def next_places(widened):
    seen = {(chunk["document_id"], chunk["revision"], index) for score, chunk in widened for index in chunk["shown"]}
    places = {}  # {문서 번호: 이어 읽을 곳}
    for score, chunk in widened:
        document_id = chunk["document_id"]
        if document_id is None or document_id in places:
            continue
        following = max(chunk["shown"]) + 1
        while (document_id, chunk["revision"], following) in seen:
            following += 1
        places[document_id] = {"document_id": document_id, "revision": chunk["revision"],
                               "path": chunk["path"], "location": chunk["location"], "next": following,
                               "similarity": chunk.get("similarity", 0)}
    return list(places.values())


# 이어 읽을 곳을 한 줄로. 파일 이름만으로는 무슨 내용인지 몰라서 본 곳(쪽, 제목)도 적음. 도구로 읽은 뒤에는 본 곳이 없음
def describe_place(place):
    where = f" (본 곳: {place['location']})" if place.get("location") else ""
    return f"문서 {place['document_id']}: {place['path']}{where}"


# 이어 읽을 곳 두 목록을 합침. 같은 문서가 양쪽에 있으면 first의 것만 남김
def merge_places(first, second):
    known = {place["document_id"] for place in first}
    return first + [place for place in second if place["document_id"] not in known]


# 이번 질문에서 책장에서 뺀 문서(removed: 번호들)를 자리 목록에서 지움
def without_removed(places, removed):
    return [place for place in places or [] if place["document_id"] not in (removed or [])]


# 책장 문서를 start번 조각부터 읽음 → files.read와 같은 모양 {"status": 결과, ...}. start가 None이면 끝까지 읽은 문서
# stamp: 찾았을 때의 판 번호(revision). 지금과 다르면 조각 번호가 밀렸을 수 있어 처음부터 읽음. None이면 처음 읽는 문서라 견주지 않음
# ok: 읽음 / end: 더 읽을 것이 없음 / missing: 책장에서 빠짐 / offline: DB에 연결 안 됨
def read(document_id, start, stamp):
    rows = documents.load(document_id)
    if rows is None:
        return {"status": "offline"}
    if not rows:
        return {"status": "missing"}
    now = rows[0]["revision"]
    changed = stamp is not None and now != stamp
    if changed:
        start = 0
    if start is None or start >= len(rows):
        return {"status": "end"}
    parts, following = files.take([(row["location"], row["content"]) for row in rows], start)
    print(f"  [책장] {rows[0]['path']} {start}번부터 읽음 (전체 {len(rows)}조각)")
    return {"status": "ok", "parts": parts, "next": following, "total": len(rows), "stamp": now, "changed": changed}


# 찾은 조각에 기기에서 넣은 문서(PC 문서)가 있는지. README와 library 문서만 아니면 모두 있다고 봄
# 출처를 모르는 조각도 있다고 봄: 새 출처를 더하고 여기를 잊어도, 안 묻는 쪽이 아니라 묻는 쪽으로 틀리게
def has_device(results):
    return any(chunk["document_id"] is not None and chunk.get("source") != "library" for score, chunk in results)


# 검색 결과를 프롬프트(나중엔 도구 결과)에 넣을 글로
def docs_text(results, db_ok):
    parts = [documents.chunk_text(chunk) for score, chunk in results]
    if not db_ok:
        parts.append("(책장 문서를 불러오지 못함. 책장에 관련 내용이 있는지 없는지 모름)")
    return "\n\n".join(parts) or "(관련 자료 없음)"


# search_code가 볼 파일 하나를 줄 목록으로. 막은 곳, 비밀 열쇠가 든 파일, 못 읽는 파일이면 None
# 파일 읽기(files.read)와 같은 검사를 씀: 한쪽만 막으면 다른 쪽으로 새어 나옴
def read_lines(path):
    try:
        real = files.locate(path)
        if real is None or files.has_key(real):
            return None
        return real.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError) as error:  # 권한 없음 / utf-8이 아닌 글자 (UnicodeDecodeError는 ValueError의 한 종류)
        print(f"  [코드 검색] {path.name} 건너뜀 ({type(error).__name__})")
        return None


# 긴 줄은 keyword 둘레 LINE_CHARS자만 남김. 잘린 쪽에는 …을 붙임
def cut_line(line, keyword):
    if len(line) <= LINE_CHARS:
        return line
    before = max(0, (LINE_CHARS - len(keyword)) // 2)  # keyword 앞에 남길 글자 수
    start = max(0, line.index(keyword) - before)
    start = min(start, len(line) - LINE_CHARS)  # keyword가 줄 끝에 있으면 앞을 더 보여 줌
    end = start + LINE_CHARS
    return ("…" if start > 0 else "") + line[start:end] + ("…" if end < len(line) else "")


# 프로젝트 폴더의 .md, .py에서 keyword가 들어간 줄 찾기 (책장 문서는 search_documents가 맡음)
def search_code(keyword):
    if not keyword.strip():  # 빈 글자는 모든 줄에 들어 있음
        return "오류: 찾을 단어가 비어 있음"
    library = documents.library_dir().resolve()  # .env로 위치를 바꿔도 그 폴더를 뺌
    results, total, skipped = [], 0, 0  # results에는 보여 줄 줄만 담고, 개수는 total로 끝까지 셈
    for folder, dirs, names in os.walk(BASE):
        # dirs를 그 자리에서 고치면 os.walk가 빠진 폴더에는 아예 들어가지 않음
        dirs[:] = sorted(d for d in dirs if not files.is_link(Path(folder) / d)
                         and files.can_enter(Path(folder) / d, top=False)
                         and (Path(folder) / d).resolve() != library)
        for name in sorted(names):
            path = Path(folder) / name
            if path.suffix not in (".md", ".py") or files.is_link(path) or not files.can_list(path):
                continue  # .md, .py만 검색. FILE_BLOCK에 적은 파일은 뺌
            if DOCS in path.parents and path.relative_to(DOCS).as_posix() not in DOCS_FILES:
                continue
            lines = read_lines(path)
            if lines is None:
                skipped += 1
                continue
            for i, line in enumerate(lines):
                if keyword in line:  # 이 줄에 keyword가 있으면
                    total += 1
                    if len(results) < CODE_LINES:
                        results.append(f"{path.relative_to(BASE)}:{i + 1}: {cut_line(line, keyword)}")  # "파일:줄번호: 내용"
    unseen = f" (열쇠가 들었거나 못 읽은 파일 {skipped}개는 못 봤음. 더 있을 수 있음)" if skipped else ""
    if not results:
        return "찾지 못했음" + unseen
    more = f", 앞의 {CODE_LINES}개만 보여 줌. 나머지는 더 긴 말로 찾기 (예: def {keyword})" if total > CODE_LINES else ""
    return f"모두 {total}줄 찾음{more}{unseen}\n" + "\n".join(results)