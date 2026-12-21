from pathlib import Path

from chunking import chunk_by_heading
from embedding import build_index, top_k_search

BASE = Path(__file__).parent  # C:\AI, 케이가 볼 수 있는 범위
DOC_FILES = [("README.md", "### "), ("docs/ROADMAP.md", "## ")]  # (파일, 자를 제목)
DOC_INDEX = []  # init()이 채움


def load_docs():
    chunks = []
    for name, heading in DOC_FILES:
        text = (Path(__file__).parent / name).read_text(encoding="utf-8")
        for part in chunk_by_heading(text, heading):
            if len(part) >= 50:                      # 제목만 있는 짧은 조각은 버림
                chunks.append(f"[{name}] {part}")    # 출처를 앞에 붙임
    return chunks

def init():
    global DOC_INDEX
    DOC_INDEX = build_index(load_docs())  # 시작할 때 한 번만 임베딩


def search_docs(query, k=3):
    return top_k_search(query, DOC_INDEX, k=k, threshold=0.3)  # 0.3 미만은 관계없는 문서로 봄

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