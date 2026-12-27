# search_code 시험. tmp_path(임시 폴더)를 프로젝트 폴더로 씀
import os
import subprocess

import pytest

import docs_search
import files


# 임시 폴더는 AppData 아래라 원래는 막혀서, 건너뛸 폴더를 비움
@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "SKIP_DIRS", set())
    monkeypatch.setattr(docs_search, "BASE", tmp_path)
    monkeypatch.setattr(docs_search, "DOCS", tmp_path / "docs")
    (tmp_path / "보통.py").write_text("찾을말 = 1", encoding="utf-8")
    return tmp_path


def test_막은_폴더와_파일은_찾지_않음(project, monkeypatch):
    (project / "개인").mkdir()
    (project / "개인" / "일기.md").write_text("찾을말 숨긴말", encoding="utf-8")
    (project / "비밀.md").write_text("찾을말 숨긴말", encoding="utf-8")
    monkeypatch.setattr(files, "BLOCK", ["개인", "비밀.md"])
    assert docs_search.search_code("찾을말") == "모두 1줄 찾음\n보통.py:1: 찾을말 = 1"
    assert docs_search.search_code("숨긴말") == "찾지 못했음"  # 막은 곳은 못 읽은 개수에도 안 셈


def test_열쇠나_못_읽는_파일은_건너뛰고_알림(project):
    key = "-----BEGIN " + "PRIVATE KEY-----"  # 나눠 적음: 붙여 적으면 이 시험 파일도 열쇠 파일로 잡힘
    (project / "가열쇠.md").write_text(key + "\n찾을말 숨긴말", encoding="utf-8")
    (project / "나깨짐.md").write_bytes("찾을말".encode("cp949"))
    text = docs_search.search_code("찾을말")
    assert "모두 1줄 찾음" in text and "2개는 못 봤음" in text  # 찾았을 때도 알림
    assert "2개는 못 봤음" in docs_search.search_code("숨긴말")


def test_빈_말은_찾지_않음(project):
    assert docs_search.search_code(" ").startswith("오류")


def test_docs에서는_design만_찾음(project):
    for name in ("docs/design.md", "docs/todo.md", "docs/옛것/design.md", "todo.md"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text("메모말", encoding="utf-8")
    found = docs_search.search_code("메모말").replace("\\", "/")
    assert found == "모두 2줄 찾음\ntodo.md:1: 메모말\ndocs/design.md:1: 메모말"


def test_많으면_모두_몇_줄인지_알림(project):
    (project / "많음.py").write_text("여러말\n" * 12, encoding="utf-8")
    first, *lines = docs_search.search_code("여러말").splitlines()
    assert "모두 12줄" in first and "앞의 10개만" in first and len(lines) == 10
    (project / "많음.py").write_text("여러말\n" * 10, encoding="utf-8")
    assert docs_search.search_code("여러말").splitlines()[0] == "모두 10줄 찾음"


# 링크를 따라가면 프로젝트 밖의 글까지 나옴. 폴더 정션은 진짜로 만들고,
# 파일 링크는 윈도우에서 관리자 권한이 필요해서 is_link가 링크라고 답하게만 함
def test_링크는_따라가지_않음(project, tmp_path_factory, monkeypatch):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "밖.md").write_text("찾을말", encoding="utf-8")
    link = project / "문"
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True)
    else:
        link.symlink_to(outside, target_is_directory=True)
    assert (link / "밖.md").exists()  # 문이 정말 이어졌는지
    assert docs_search.search_code("찾을말") == "모두 1줄 찾음\n보통.py:1: 찾을말 = 1"
    assert [file["name"] for file in files.scan(str(project))[0]] == ["보통.py"]  # 파일 찾기도 같게
    monkeypatch.setattr(files, "is_link", lambda path: path.name in ("문", "보통.py"))
    assert docs_search.search_code("찾을말") == "찾지 못했음"


# 낱말이 줄의 앞, 가운데, 끝 어디에 있어도 결과에 남아야 함
@pytest.mark.parametrize("before, after", [(0, 12000), (6000, 6000), (12000, 0)])
def test_긴_줄은_낱말_둘레만_보여_줌(project, before, after):
    (project / "긴줄.py").write_text("가" * before + "긴말" + "나" * after, encoding="utf-8")
    text = docs_search.search_code("긴말").splitlines()[1].removeprefix("긴줄.py:1: ")
    assert "긴말" in text and len(text.strip("…")) == docs_search.LINE_CHARS
    assert text.startswith("…") == (before > 0) and text.endswith("…") == (after > 0)  # 잘린 쪽에만


def test_짧은_줄은_그대로_보여_줌(project):
    line = "긴말" + "가" * (docs_search.LINE_CHARS - 2)  # 딱 300자
    (project / "긴줄.py").write_text(line, encoding="utf-8")
    assert docs_search.search_code("긴말") == f"모두 1줄 찾음\n긴줄.py:1: {line}"


# 걸리면 search_code가 그 파일을 못 보고, 못 찾을 때마다 "못 읽은 파일"이 붙음
def test_프로젝트_코드는_열쇠_파일로_잡히지_않음():
    code = [*docs_search.BASE.glob("*.py"), *docs_search.BASE.glob("tests/*.py")]
    assert [path.name for path in code if files.has_key(path)] == []


# 책장 조각 하나. 한 쪽에 조각이 여러 개라고 봄 (위치가 모두 같음)
def piece(document_id, index, location="1쪽"):
    return {"document_id": document_id, "revision": 1, "chunk_index": index,
            "path": f"{document_id}.pdf", "location": location, "content": f"글{index}"}


# found: 찾은 조각들 (문서 번호, 조각 번호), 등수 순서 → 문서마다 이어 읽을 조각 번호
@pytest.mark.parametrize("found, expected", [
    ([(1, 13)], {1: 15}),  # 12~14를 보여 줌
    ([(1, 4), (1, 5)], {1: 7}),  # 첫째가 3~5, 둘째가 6을 보여 줌
    ([(1, 30), (1, 4)], {1: 32}),  # 떨어진 두 곳이면 등수가 높은 쪽
    ([(2, 8), (1, 13)], {2: 10, 1: 15}),  # 문서마다 따로
    ([(None, 3)], {}),  # README는 뺌
])
def test_보여_준_조각_다음부터_이어_읽음(monkeypatch, found, expected):
    monkeypatch.setattr(docs_search.documents, "neighbors", lambda chunks: [
        piece(chunk["document_id"], chunk["chunk_index"] + step) for chunk in chunks
        if chunk["document_id"] is not None for step in (-1, 1)])
    widened = docs_search.widen([(1.0, piece(*item)) for item in found])
    places = docs_search.next_places(widened)
    assert [(place["document_id"], place["next"]) for place in places] == list(expected.items())


def test_앞뒤를_못_읽으면_찾은_조각_다음부터(monkeypatch):
    monkeypatch.setattr(docs_search.documents, "neighbors", lambda chunks: None)  # DB 실패
    widened = docs_search.widen([(1.0, piece(1, 13))])
    assert docs_search.next_places(widened) == [{"document_id": 1, "revision": 1, "path": "1.pdf", "location": "1쪽", "next": 14, "similarity": 0}]


def test_판이_다르면_따로_봄(monkeypatch):
    monkeypatch.setattr(docs_search.documents, "neighbors", lambda chunks: [])
    old, new = piece(1, 14), {**piece(1, 15), "revision": 2}  # 검색하는 사이 문서가 바뀜
    widened = docs_search.widen([(1.0, old), (0.9, new)])
    assert [(place["revision"], place["next"]) for place in docs_search.next_places(widened)] == [(1, 15)]


# 책장 문서 하나: 조각 다섯 개, 판 번호 2. 조각 하나가 1,400자라 한 번에 두 개씩 읽음
def shelf_rows():
    return [{"path": "힙.pdf", "revision": 2, "location": f"{i + 1}쪽", "content": str(i) * 1400} for i in range(5)]


# start번부터, 찾았을 때의 판이 stamp → 읽은 쪽들, 다음 번호, 바뀌었는지
@pytest.mark.parametrize("start, stamp, pages, following, changed", [
    (1, 2, ["2쪽", "3쪽"], 3, False),
    (3, 2, ["4쪽", "5쪽"], None, False),  # 끝까지 읽음
    (3, 1, ["1쪽", "2쪽"], 2, True),  # 그사이 바뀌었으면 처음부터
    (None, 1, ["1쪽", "2쪽"], 2, True),  # 끝까지 읽은 뒤에 바뀜
])
def test_책장_문서를_이어_읽음(monkeypatch, start, stamp, pages, following, changed):
    monkeypatch.setattr(docs_search.documents, "load", lambda document_id: shelf_rows())
    result = docs_search.read(11, start, stamp)
    assert (result["status"], [place for place, text in result["parts"]]) == ("ok", pages)
    assert (result["next"], result["total"], result["stamp"], result["changed"]) == (following, 5, 2, changed)


@pytest.mark.parametrize("rows, start, status", [
    (None, 1, "offline"),  # DB 실패
    ([], 1, "missing"),  # 숨겼거나 없음
    (shelf_rows(), 5, "end"),  # 찾은 곳이 문서의 끝이었음
    (shelf_rows(), None, "end"),  # 이미 끝까지 읽음
])
def test_책장_문서를_못_읽은_까닭을_나눠서_알림(monkeypatch, rows, start, status):
    monkeypatch.setattr(docs_search.documents, "load", lambda document_id: rows)
    assert docs_search.read(11, start, 2) == {"status": status}


# 1번 문서는 두 곳을 찾음(0.35, 0.45), 2번은 의미 검색에 없고 키워드로만 찾음
def test_문서마다_가장_높은_의미_점수를_붙임():
    word_only = piece(2, 7)
    results = [(0.03, piece(1, 4)), (0.02, word_only), (0.01, piece(1, 5))]
    scored = docs_search.add_similarity(results, [(0.45, piece(1, 5)), (0.35, piece(1, 4)), (0.9, piece(3, 1))])
    assert [(score, chunk["similarity"]) for score, chunk in scored] == [(0.03, 0.45), (0.02, 0), (0.01, 0.45)]
    assert "similarity" not in word_only  # 키워드 색인의 조각은 그대로