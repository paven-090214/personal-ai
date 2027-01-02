# 파일 도구 시험. 진짜 모델, DB, 파일은 쓰지 않음
# 실행: .venv\Scripts\python -m pytest tests
from datetime import datetime

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import chat
import files
import tools
from test_docs_search import shelf_rows

OLD = {"device_id": "main", "path": "C:/옛것.md"}  # 앞에서 찾아 둔 파일
NEW = {"device_id": "main", "path": "C:/새것.md"}  # 이번에 찾은 파일
READING = {**OLD, "next": 4, "total": 20, "stamp": [1, 10]}  # OLD를 4번째 조각까지 읽음
# files.find가 못 찾았을 때의 결과
NOT_FOUND = {"files": [], "total": 0, "waiting": [], "refreshing": [], "failed": [], "missed": 0}


# 책장은 비어 있는 것으로 봄. autouse: 이 파일의 모든 시험에 저절로 적용
@pytest.fixture(autouse=True)
def empty_shelf(monkeypatch):
    monkeypatch.setattr(tools.documents, "find", lambda document_id: None)


# 가짜 모델: 생각하지 않고, 적어 둔 대답을 차례대로 내놓음
class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


# 도구를 적어 둔 순서대로 부르고 마지막 상태를 돌려줌
# rounds: 모델의 대답마다 부를 도구들. 예: [[("find_files", {"query": "과제"})], [("read_file", {"number": 1})]]
def run(rounds, **state):
    replies = [AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{i}-{j}"}
                                         for j, (name, args) in enumerate(calls)])
               for i, calls in enumerate(rounds)]
    agent = create_agent(FakeModel(messages=iter(replies + [AIMessage("끝")])), tools=tools.ALL,
                         state_schema=chat.KeiState)
    return agent.invoke({"messages": [{"role": "user", "content": "질문"}], **state})


def test_못_찾으면_옛_목록을_비움(monkeypatch):
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: NOT_FOUND)
    state = run([[("find_files", {"query": "없는파일"})]], found_files=[OLD])
    assert state["found_files"] == []

# 시험하는 동안 files.find는 늘 NEW를 찾고, files.read는 읽은 (경로, 시작 번호)를 적어 두기만 함
@pytest.fixture
def reads(monkeypatch):
    done = []

    def fake_read(path, start=0, stamp=None):
        done.append((path, start))
        return {"status": "ok", "parts": [("", "글")], "next": start + 4, "total": 20, "stamp": [1, 10], "changed": False}

    new = {**NEW, "size": 1, "modified": datetime(2026, 12, 25)}
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: {**NOT_FOUND, "files": [new], "total": 1})
    monkeypatch.setattr(files, "read", fake_read)
    return done


def test_찾기와_함께_부른_읽기는_미룸(reads):
    run([[("find_files", {"query": "새것"}), ("read_file", {"number": 1})],
         [("read_file", {"number": 1})]], found_files=[OLD])
    assert reads == [(NEW["path"], 0)]


def test_이어_읽기_둘은_하나만(reads):
    run([[("read_more", {}), ("read_more", {})],
                  [("read_more", {})]], reading=READING)
    assert reads == [(OLD["path"], 4), (OLD["path"], 8)]


def test_파일_두_개를_함께_읽기는_됨(reads):
    run([[("read_file", {"number": 1}), ("read_file", {"number": 2})]], found_files=[OLD, NEW])
    assert reads == [(OLD["path"], 0), (NEW["path"], 0)]


# 파일 읽기가 늘 status로 실패하게 함
def fail_reading(monkeypatch, status):
    monkeypatch.setattr(files, "read", lambda path, start=0, stamp=None: {"status": status})


def test_새_파일에_연결이_안_되면_그_파일을_기억함(monkeypatch):
    fail_reading(monkeypatch, "offline")
    state = run([[("read_file", {"number": 1})]], found_files=[NEW], reading=READING)
    assert state["reading"] == {**NEW, "next": 0, "total": None, "stamp": None}
    assert "아직 못 읽음" in chat.files_text(state)


def test_새_파일이_없으면_읽던_파일을_비움(monkeypatch):
    fail_reading(monkeypatch, "missing")
    state = run([[("read_file", {"number": 1})]], found_files=[NEW], reading=READING)
    assert state["reading"] == {}


def test_이어_읽다_연결이_끊기면_읽던_곳을_지킴(monkeypatch):
    fail_reading(monkeypatch, "offline")
    state = run([[("read_more", {})]], reading=READING)
    assert state["reading"] == READING


def test_종류는_말한_확장자_그대로_씀():
    assert tools.parse_kinds("jpg, .PAK") == {".jpg", ".pak"}
    assert tools.parse_kinds("pptx, tar.gz") == {".pptx", ".tar.gz"}
    assert tools.parse_kinds(" , ") == set()


def test_많이_찾으면_종류별_개수를_알림(reads, monkeypatch):
    new = {**NEW, "size": 1, "modified": datetime(2026, 12, 25)}
    many = {**NOT_FOUND, "files": [new], "total": 1817, "kinds": [(".jpg", 1801), (".png", 16)]}
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: many)
    state = run([[("find_files", {"query": "background"})]])
    assert ".jpg 1801개, .png 16개" in state["messages"][2].text


# "D 드라이브 그림 폴더의 포토샵 파일": 이름만 빼고 다시 찾고, 종류·폴더·드라이브는 지킴. 읽지는 않음
def test_이름과_종류로_못_찾으면_이름을_빼고_찾음(reads, monkeypatch):
    calls = []

    def fake_find(query="", kinds=None, start=None, end=None, folder="", drive=None, limit=10):
        calls.append((query, kinds, folder, drive))
        if query:  # 이름으로는 D에 없고 다른 드라이브에만 있음
            return NOT_FOUND if drive else {**NOT_FOUND, "total": 1}
        return {**NOT_FOUND, "files": [{**NEW, "size": 1, "modified": datetime(2026, 12, 25)}], "total": 1}

    monkeypatch.setattr(files, "drives", lambda: ["C:\\", "D:\\"])
    monkeypatch.setattr(files, "find", fake_find)
    state = run([[("find_files", {"query": "포토샵", "kinds": "psd", "folder": "그림", "drive": "D"})],
                 [("read_file", {"number": 1})]])
    assert calls[-1] == ("", {".psd"}, "그림", "D:\\")
    assert "이름 조건을 빼고 찾은 다른 후보" in state["messages"][2].text
    assert state["found_files"] == [NEW]
    assert reads == []


def test_종류를_말하지_않으면_이름을_빼지_않음(monkeypatch):
    calls = []
    monkeypatch.setattr(files, "find", lambda query="", *args, **kwargs: calls.append(query) or NOT_FOUND)
    state = run([[("find_files", {"query": "졸업사진"})]])
    assert calls == ["졸업사진"]
    assert state["found_files"] == []


# 날짜, 폴더, 이름을 차례로 빼고 찾아도 D만 봄
def test_말한_드라이브에_없으면_다른_곳은_안_봤다고_알림(monkeypatch):
    calls = []

    def fake_find(query="", kinds=None, start=None, end=None, folder="", drive=None, limit=10):
        calls.append(drive)
        return NOT_FOUND

    monkeypatch.setattr(files, "drives", lambda: ["C:\\", "D:\\"])
    monkeypatch.setattr(files, "find", fake_find)
    state = run([[("find_files", {"query": "과제", "kinds": "pdf", "drive": "D", "folder": "학교", "start_date": "2026-12-01"})]])
    assert calls == ["D:\\"] * 4  # 말한 그대로, 날짜 빼고, 폴더 빼고, 이름 빼고
    assert "다른 드라이브(C:\\)는 안 봤음" in state["messages"][2].text
    assert "날짜 / 날짜·폴더 / 이름 조건을 빼고 다시 찾아봐도 0개" in state["messages"][2].text
    assert state["found_files"] == []


# 같은 시험을 조건만 바꿔 세 번 함. asked: 케이가 적은 조건, dropped: 빼고 찾았다고 적혀야 하는 조건
@pytest.mark.parametrize("asked, dropped", [
    ({"start_date": "2026-12-01"}, ["날짜"]),
    ({"folder": "학교"}, ["폴더"]),
    ({"start_date": "2026-12-01", "folder": "학교"}, ["날짜", "폴더"]),
])
def test_조건을_빼고_찾은_후보는_다음_질문에서만_읽음(reads, monkeypatch, asked, dropped):
    found = files.find()  # reads가 준비한, NEW를 찾은 결과

    def fake_find(query="", kinds=None, start=None, end=None, folder="", drive=None, limit=10):
        return NOT_FOUND if start or folder else found

    monkeypatch.setattr(files, "find", fake_find)
    read = [("read_file", {"number": 1})]
    # 조건 없이 다시 찾아도 같은 질문에서는 읽지 않음
    state = run([[("find_files", {"query": "새것", **asked})], [("find_files", {"query": "새것"})], read])
    assert state["dropped"] == dropped
    assert reads == []
    # 다음 질문: KEEP에 있는 칸만 가져감
    run([read], **{key: state[key] for key in chat.KEEP if key in state})
    assert reads == [(NEW["path"], 0)]


def test_이름과_종류를_말하지_않으면_조건을_빼지_않음(monkeypatch):
    calls = []
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: calls.append(args) or NOT_FOUND)
    run([[("find_files", {"folder": "없는폴더", "start_date": "2026-12-01"})]])
    assert len(calls) == 1  # 말한 그대로 한 번만. 빼고 찾으면 PC의 모든 파일이 나옴


# 없는 날짜, 앞뒤가 바뀐 날짜
@pytest.mark.parametrize("start, end", [("2026-13-40", ""), ("2026-12-31", "2026-01-01")])
def test_날짜가_틀리면_옛_파일을_읽지_않음(reads, start, end):
    state = run([[("find_files", {"query": "새것", "start_date": start, "end_date": end})],
                 [("read_file", {"number": 1})]], found_files=[OLD])
    assert state["messages"][2].text.startswith("오류")
    assert reads == []


# 맨 뒤에 적으면 케이가 빼먹고 없다고만 함
@pytest.mark.parametrize("reason", ["waiting", "failed"])
def test_못_본_드라이브는_첫_문장에_알림(monkeypatch, reason):
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: {**NOT_FOUND, reason: ["D:\\"]})
    state = run([[("find_files", {"query": "과제"})]])
    first = state["messages"][2].text.split(". ")[0]
    assert "D:\\" in first and "있는지 없는지 모름" in first


def test_없는_드라이브면_찾지_않고_볼_수_있는_드라이브를_알림(monkeypatch):
    calls = []
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: calls.append(args) or NOT_FOUND)
    monkeypatch.setattr(files, "drives", lambda: ["C:\\", "D:\\"])
    state = run([[("find_files", {"query": "과제", "drive": "E"})]], found_files=[OLD])
    assert calls == []
    assert "볼 수 있는 드라이브: C:\\, D:\\" in state["messages"][2].text
    assert state["found_files"] == []


# 4번째까지 읽은 파일, 끝까지 읽은 파일(None) 두 가지로 시험
@pytest.mark.parametrize("start", [4, None])
def test_읽던_파일이_바뀌면_처음부터_읽었다고_알림(monkeypatch, start):
    asked = []

    def fake_read(path, start=0, stamp=None):
        asked.append((start, stamp))
        return {"status": "ok", "parts": [("", "글")], "next": 3, "total": 21, "stamp": [2, 11], "changed": True}

    monkeypatch.setattr(files, "read", fake_read)
    state = run([[("read_more", {})]], reading={**READING, "next": start})
    text = state["messages"][2].text
    assert asked == [(start, [1, 10])]  # 읽던 곳과 옛 도장을 건네줌
    assert "그사이 바뀌어서" in text and "21조각 중 1~3번째" in text
    assert state["reading"] == {**OLD, "next": 3, "total": 21, "stamp": [2, 11]}


# following: 다음 시작 번호. 20조각 중 8번째까지 읽음, 끝까지 읽음(None)
@pytest.mark.parametrize("following, notice", [(8, "20조각 중 8번째까지 읽었고 12조각 남음"), (None, "")])
def test_남은_조각이_있으면_내용_뒤에도_알림(monkeypatch, following, notice):
    result = {"status": "ok", "parts": [("", "글")], "next": following, "total": 20, "stamp": [1, 10], "changed": False}
    monkeypatch.setattr(files, "read", lambda path, start=0, stamp=None: result)
    state = run([[("read_more", {})]], reading=READING)
    after = state["messages"][2].text.split("--- 파일 내용 끝 ---")[1]
    assert notice in after
    assert bool(after) == bool(notice)  # 끝까지 읽었으면 아무것도 덧붙이지 않음


def test_못_읽은_것은_읽은_횟수에_세지_않음(reads):
    read = [("read_file", {"number": 1})]
    # 목록이 비어 두 번 헛부른 뒤에 찾아도 읽을 수 있음. 정말 읽는 것은 두 번까지
    state = run([read, read, [("find_files", {"query": "새것"})], read, read, read])
    assert reads == [(NEW["path"], 0), (NEW["path"], 0)]
    assert "2번까지만" in state["messages"][-2].text


def test_찾기만_했으면_아직_읽지_않았다고_알림(reads):
    state = run([[("find_files", {"query": "새것"})]])
    assert "내용은 읽지 않았음" in state["messages"][2].text


# 책장 문서: 조각 다섯 개를 한 번에 두 개씩 읽음 (test_docs_search의 가짜 문서)
SHELF = {"document_id": 11, "revision": 2, "path": "힙.pdf", "next": 1}
READ_SHELF = ("read_more", {"document_id": 11})


@pytest.fixture
def shelf(monkeypatch):
    monkeypatch.setattr(tools.docs_search.documents, "load", lambda document_id: shelf_rows())


# "그 pdf 이어서": pdf 때문에 저절로 찾은 자리(4)가 아니라 앞에서 본 자리(1)부터. 읽은 자리는 다음 질문까지 남음
def test_책장_문서는_앞에서_본_자리부터_이어_읽음(shelf):
    state = run([[READ_SHELF]], seen_docs=[SHELF], new_docs=[{**SHELF, "next": 4}])
    assert "5조각 중 2~3번째" in state["messages"][2].text
    assert (state["seen_docs"], state["moved_docs"]) == ([{**SHELF, "next": 3}], [11])
    state = run([[READ_SHELF], [("read_more", {})]], seen_docs=[SHELF])
    assert "5조각 중 4~5번째" in state["messages"][4].text
    assert state["reading"] == {"document_id": 11, "path": "힙.pdf", "next": None, "total": 5, "stamp": 2}


def test_책장_문서가_바뀌었으면_처음부터_읽음(shelf):
    state = run([[READ_SHELF]], seen_docs=[{**SHELF, "revision": 1, "next": 4}])
    assert "그사이 바뀌어서" in state["messages"][2].text
    assert state["seen_docs"] == [{**SHELF, "next": 2}]


# rows: DB가 준 것, following: 이어 읽을 곳 → 케이에게 준 글, 프롬프트에 보이는 상태
@pytest.mark.parametrize("rows, following, told, shown", [
    (None, 1, "책장 DB에 연결할 수 없어", "아직 못 읽음"),
    (shelf_rows(), 5, "이 뒤에는 더 없음", "끝까지 읽음"),
    ([], 1, "책장에서 빠진 문서", ""),
])
def test_책장_문서를_못_읽으면_까닭을_알림(monkeypatch, rows, following, told, shown):
    monkeypatch.setattr(tools.docs_search.documents, "load", lambda document_id: rows)
    state = run([[READ_SHELF]], seen_docs=[{**SHELF, "next": following}])
    assert told in state["messages"][2].text
    assert shown in chat.files_text(state) and bool(shown) == bool(state["reading"])


# 목록에서 고른 문서: 내용을 본 적이 없어도 처음부터 읽고, "바뀌어서"라고 하지 않음. 그다음에는 이어 읽음
def test_본_적_없는_책장_문서는_처음부터_읽음(shelf, monkeypatch):
    monkeypatch.setattr(tools.documents, "find", lambda document_id: {"id": document_id, "path": "봇.md"})
    state = run([[("read_more", {"document_id": 29})], [("read_more", {})]], seen_docs=[SHELF])
    text = state["messages"][2].text
    assert text.startswith("봇.md\n(전체 5조각 중 1~2번째") and "바뀌어서" not in text
    assert "5조각 중 3~" in state["messages"][4].text and state["reading"]["document_id"] == 29


# read_file에 책장 번호를 넣으면 그 문서를 콕 집어 알려 줌. 책장에도 없거나 뺀 문서면 원래 오류
@pytest.mark.parametrize("found, document, told", [
    ([], {"path": "봇.md", "deleted_at": None}, "document_id=29"),
    ([OLD], {"path": "봇.md", "deleted_at": None}, "document_id=29"),
    ([OLD], {"path": "봇.md", "deleted_at": "어제"}, "번호는 1부터 1까지"),
    ([], None, "목록이 비어 있음"),
])
def test_파일_읽기에_책장_번호를_넣으면_알려_줌(monkeypatch, found, document, told):
    monkeypatch.setattr(tools.documents, "find", lambda document_id: document)
    state = run([[("read_file", {"number": 29})]], found_files=found)
    assert told in state["messages"][2].text


# 책장에 없는 번호와, DB가 끊겨서 모르는 것을 나눠 알림
def test_없는_번호와_모르는_번호를_나눠_알림(monkeypatch):
    def broken(document_id):
        raise tools.OperationalError
    for find, told in ((lambda document_id: None, "99번 문서는 없음"), (broken, "연결할 수 없어")):
        monkeypatch.setattr(tools.documents, "find", find)
        state = run([[("read_more", {"document_id": 99})]], reading=READING)
        assert told in state["messages"][2].text and state["reading"] == READING


# 책장에서 뺀 문서: find는 숨긴 것도 찾지만, load가 글을 주지 않음
def test_책장에서_뺀_문서는_번호를_알아도_못_읽음(monkeypatch):
    monkeypatch.setattr(tools.documents, "find", lambda document_id: {"id": document_id, "path": "뺀것.md"})
    monkeypatch.setattr(tools.documents, "load", lambda document_id: [])
    state = run([[("read_more", {"document_id": 28})]])
    assert state["messages"][2].text == "뺀것.md: 책장에서 빠진 문서라 읽을 수 없음"


def test_두_문서를_번갈아_읽어도_자리를_지킴(shelf, monkeypatch):
    monkeypatch.setattr(tools.documents, "find", lambda document_id: {"id": document_id, "path": f"{document_id}.md"})
    state = run([[("read_more", {"document_id": 29})], [("read_more", {"document_id": 30})]])
    state = run([[("read_more", {"document_id": 29})]], reading=state["reading"], seen_docs=state["seen_docs"])
    assert "5조각 중 3~" in state["messages"][2].text


# 저절로 찾은 자리가 가운데여도, 읽던 중이어도, 끝까지 읽었어도(None), 처음부터 읽어 달라고 하면 처음부터
@pytest.mark.parametrize("number, before", [
    (11, {"new_docs": [{**SHELF, "next": 4}]}),
    (0, {"reading": {"document_id": 11, "path": "힙.pdf", "next": 3, "total": 5, "stamp": 2}}),
    (11, {"reading": {"document_id": 11, "path": "힙.pdf", "next": None, "total": 5, "stamp": 2}}),
])
def test_처음부터_읽어_달라면_본_곳이_있어도_처음부터(shelf, number, before):
    state = run([[("read_more", {"document_id": number, "from_start": True})]], **before)
    assert "5조각 중 1~2번째" in state["messages"][2].text


# 어느 쪽을 먼저 불러도 미룸. 다시 부르면 읽음
@pytest.mark.parametrize("calls, at", [([("list_documents", {}), READ_SHELF], 3), ([READ_SHELF, ("list_documents", {})], 2)])
def test_목록과_함께_부른_읽기는_미룸(shelf, monkeypatch, calls, at):
    monkeypatch.setattr(tools.documents, "list_page", lambda *args: None)
    state = run([calls, [READ_SHELF]], seen_docs=[SHELF])
    assert state["messages"][at].text == tools.WAIT_TEXT
    assert "5조각 중 2~3번째" in state["messages"][5].text


def test_책장_문서와_파일을_함께_읽지_않음(shelf, reads):
    state = run([[("read_file", {"number": 1}), READ_SHELF]], found_files=[OLD], seen_docs=[SHELF])
    assert reads == [(OLD["path"], 0)]
    assert state["reading"]["path"] == OLD["path"]


# 한 번에 두 번 찾아도 둘 다 남고, 케이가 일부러 찾은 자리(3)가 저절로 찾은 자리(4)와 앞에서 본 자리(1)를 이김
def test_케이가_찾은_책장_문서도_이어_읽음(shelf, monkeypatch):
    chunks = {"삽입": {"document_id": 11, "chunk_index": 2, "path": "힙.pdf"},
              "정렬": {"document_id": 21, "chunk_index": 0, "path": "정렬.pdf"}}
    monkeypatch.setattr(tools, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(tools.docs_search, "search_docs", lambda query, vector: (
        [(1.0, {**chunks[query], "revision": 2, "location": "1쪽", "content": "글"})], True))
    monkeypatch.setattr(tools.docs_search.documents, "neighbors", lambda chunks: [])
    search = [("search_documents", {"query": query}) for query in chunks]
    state = run([search, [READ_SHELF]], seen_docs=[SHELF], new_docs=[{**SHELF, "next": 4}])
    assert "[힙.pdf > 1쪽] 글" in state["messages"][2].text
    assert "5조각 중 4~5번째" in state["messages"][5].text
    assert {place["document_id"]: place["next"] for place in state["seen_docs"]} == {11: None, 21: 1}
    assert state["moved_docs"] == [11, 21, 11]


def test_읽던_파일이_없으면_찾아본_책장_문서를_알려_줌():
    state = run([[("read_more", {})]], seen_docs=[{**SHELF, "location": "9쪽"}])
    assert "문서 11: 힙.pdf (본 곳: 9쪽)" in state["messages"][2].text


# 책장 문서를 3번째 조각까지 읽음. 저절로 도는 검색이 seen_docs의 자리만 1로 되돌려 놓은 상태
READING_SHELF = {"document_id": 11, "path": "힙.pdf", "next": 3, "total": 5, "stamp": 2}


# 번호를 안 줘도, 0을 줘도, 읽던 문서의 번호를 줘도 읽던 자리부터
@pytest.mark.parametrize("args", [{}, {"document_id": 0}, {"document_id": 11}])
def test_읽던_책장_문서는_검색된_자리가_아니라_읽던_자리부터(shelf, args):
    state = run([[("read_more", args)]], reading=READING_SHELF, seen_docs=[SHELF], new_docs=[{**SHELF, "next": 2}])
    assert "5조각 중 4~5번째" in state["messages"][2].text


def test_끝까지_읽은_책장_문서는_검색돼도_되돌아가지_않음(shelf):
    state = run([[READ_SHELF]], reading={**READING_SHELF, "next": None}, seen_docs=[SHELF])
    assert "문서의 끝까지 봤음" in state["messages"][2].text


def test_읽던_책장_문서가_바뀌었으면_처음부터_읽음(shelf):
    state = run([[READ_SHELF]], reading={**READING_SHELF, "stamp": 1}, seen_docs=[SHELF])
    assert "그사이 바뀌어서" in state["messages"][2].text and "5조각 중 1~2번째" in state["messages"][2].text


# 읽던 PC 파일과 찾아본 책장 문서가 함께 있으면: 번호가 없으면 파일, 있으면 문서
def test_번호가_있으면_책장_문서_없으면_읽던_파일(shelf, reads):
    state = run([[("read_more", {})]], reading=READING, seen_docs=[SHELF])
    assert reads == [(OLD["path"], 4)]
    state = run([[READ_SHELF]], reading=READING, seen_docs=[SHELF])
    assert "5조각 중 2~3번째" in state["messages"][2].text and len(reads) == 1


def test_읽던_것이_없으면_이번에_찾은_문서도_나눠서_알려_줌():
    state = run([[("read_more", {})]], seen_docs=[SHELF], new_docs=[{**SHELF, "document_id": 21, "path": "정렬.pdf"}])
    before, now = state["messages"][2].text.split("이번 질문으로 저절로 찾은 것")
    assert "문서 11" in before and "문서 21" in now
    state = run([[("read_more", {})]], new_docs=[SHELF])
    assert "문서 11" in state["messages"][2].text


def test_책장_문서도_질문_하나에_두_번까지만_읽음(shelf):
    state = run([[READ_SHELF], [READ_SHELF], [READ_SHELF]], seen_docs=[{**SHELF, "next": 0}])
    assert "2번까지만" in state["messages"][6].text


def test_책장_문서_둘을_함께_부르면_하나는_미룸(shelf):
    state = run([[READ_SHELF, ("read_more", {})]], seen_docs=[SHELF])
    assert tools.WAIT_TEXT in state["messages"][3].text


# 책장 검색과 이어 읽기를 함께 부르면 읽기만 미룸. 다시 부르면 앞에서 본 자리(1)가 아니라 새로 찾은 자리(3)부터
# seen: 앞에서 본 문서. 비어 있으면 처음 찾은 문서
@pytest.mark.parametrize("seen", [[SHELF], []])
def test_책장_검색과_함께_부른_이어_읽기는_미룸(shelf, monkeypatch, seen):
    chunk = {"document_id": 11, "chunk_index": 2, "path": "힙.pdf", "revision": 2, "location": "1쪽", "content": "글"}
    monkeypatch.setattr(tools, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(tools.docs_search, "search_docs", lambda query, vector: ([(1.0, chunk)], True))
    monkeypatch.setattr(tools.docs_search.documents, "neighbors", lambda chunks: [])
    state = run([[("search_documents", {"query": "삽입"}), READ_SHELF], [READ_SHELF]], seen_docs=seen)
    assert state["messages"][3].text == tools.WAIT_TEXT
    assert "5조각 중 4~5번째" in state["messages"][5].text