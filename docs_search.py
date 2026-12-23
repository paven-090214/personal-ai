from pathlib import Path

import documents
import readers
from chunking import chunk_by_length
from embedding import build_index, top_k_search

BASE = Path(__file__).parent  # C:\AI, 케이가 볼 수 있는 범위
README = "README.md"  # 케이 자신에 대한 설명. library에 넣지 않고 메모리에서 찾음
README_INDEX = []  # init()이 채움
THRESHOLD = 0.3  # 이보다 낮으면 관계없는 문서로 봄 (README, 책장 모두)


# 시작할 때 README만 임베딩 (책장 문서는 ingest가 미리 DB에 넣어 둠)
def init():
    global README_INDEX
    chunks = [documents.format_chunk(README, place, text)
              for place, text in chunk_by_length(readers.read(BASE / README))]
    README_INDEX = build_index(chunks)


# README와 책장 문서에서 비슷한 조각 k개 → ([(점수, 글)], 책장 검색 성공 여부)
# 책장 DB가 실패해도 README 결과는 돌려줌
def search_docs(query_vector, k=3):
    results = top_k_search(query_vector, README_INDEX, k=k, threshold=THRESHOLD)
    rows = documents.search(query_vector, k=k)
    if rows is not None:
        results += [(row["score"], documents.format_chunk(row["title"], row["location"], row["content"]))
                    for row in rows if row["score"] >= THRESHOLD]
    results.sort(key=lambda result: result[0], reverse=True)  # 점수 높은 순으로 합침
    return results[:k], rows is not None


# 검색 결과를 프롬프트(나중엔 도구 결과)에 넣을 글로
def docs_text(results, db_ok):
    parts = [text for score, text in results]
    if not db_ok:
        parts.append("(책장 문서를 불러오지 못함. 책장에 관련 내용이 있는지 없는지 모름)")
    return "\n\n".join(parts) or "(관련 자료 없음)"


def search_files(keyword):
    results = []
    # recursive glob : 특정 폴더와 그 하위 폴더까지 탐색하면서 조건에 맞는 파일이나 폴더를 찾는 기능
    for path in BASE.rglob("*"): 
        if path.suffix not in (".md", ".py"):
            continue                          # .md, .py만 검색
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if keyword in line: # 이 줄에 keyword가 있으면
                results.append(f"{path.relative_to(BASE)}:{i + 1}: {line}") # "파일:줄번호: 내용" 형태로
    if not results:
        return "찾지 못했음"
    return "\n".join(results[:10]) # 너무 많으면 10개까지만