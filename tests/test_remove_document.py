# 책장에서 빼는 도구(remove_document) 시험. 파일은 임시 폴더의 진짜 파일, 모델과 책장 DB와 임베딩은 가짜
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from psycopg import OperationalError

import chat
import documents
import shelf
import tools
from test_file_tools import FakeModel
from test_shelf import add, books, note  # noqa: F401 (books와 note는 pytest가 이름으로 찾아 씀)

REMOVE = ("remove_document", {"document_id": 0})
CUT = AIMessage("책장에서", response_metadata={"done_reason": "length"})  # 말하다가 끊긴 글


def place(number):
    return {"document_id": number, "revision": 1, "path": f"{number}.md", "next": 1}


# 책장에 note가 0번 문서로 있음. 케이와 대화 한 번 → (창에 보여 준 글들, 도구 결과 글들, 정말 바뀌었는지들)
# answers: 창마다 y는 True / kept: 다음 질문까지 가져갈 상태 (고쳐짐)
@pytest.fixture
def talk(monkeypatch, note):
    add(note)
    monkeypatch.setattr(chat, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: ([], True))
    monkeypatch.setattr(chat, "build_system", lambda *args: run.prompts.append(args[1] + args[2]) or "시스템")

    def run(rounds, answers=(), kept=None, last=AIMessage("끝")):
        replies = [AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{i}-{j}"}
                                             for j, (name, args) in enumerate(calls)])
                   for i, calls in enumerate(rounds)] + [last]
        monkeypatch.setattr(chat, "create_agent", lambda model, **settings: create_agent(
            FakeModel(messages=iter(replies)), **settings))
        shown, left, messages = [], list(answers), []

        def answer(call):
            shown.append(call["show"])
            return {"type": "approve"} if left.pop(0) else {"type": "reject", "message": chat.REFUSED}

        run.prompts = []  # 모델을 부를 때마다 프롬프트에 넣은 책장 조각, 파일, 책장 문서 글
        reply = chat.chat(chat.create_kei_agent(), messages, "질문", {} if kept is None else kept, answer)
        assert reply == (None if last is CUT else "끝")
        results = [m for m in messages if m["role"] == "tool"]
        return shown, [m["content"] for m in results], [m["artifact"] for m in results]
    return run


def test_허락해야만_뺌(talk, note, books):
    shown, texts, changed = talk([[REMOVE]], [False])
    assert "운영체제/Note.md" in shown[0] and str(note) in shown[0] and "다시 넣으면" in shown[0]
    assert books.docs[0]["deleted_at"] is None and changed == [False] and "책장에서 뺐음" not in texts[0]
    shown, texts, changed = talk([[REMOVE]], [True])
    assert books.docs[0]["deleted_at"] and changed == [True] and "책장에서 뺐음" in texts[0]
    assert books.docs[0]["chunks"] and note.exists()  # 글과 원본은 그대로


def test_뺐다가_다시_넣으면_되살아남(talk, note, books):
    talk([[REMOVE]], [True])
    assert add(note) == ("restore", "ok") and books.docs[0]["deleted_at"] is None


# 원본이 없어졌을 때만 되살릴 수 없다고 함. 빼기는 모두 할 수 있음
@pytest.mark.parametrize("state", ["here", "gone", "elsewhere", "unknown"])
def test_원본의_상태를_창과_결과에_알림(talk, monkeypatch, state):
    monkeypatch.setattr(shelf, "original_state", lambda doc: state)
    shown, texts, changed = talk([[REMOVE]], [True])
    assert tools.ORIGINALS[state] in shown[0] and tools.ORIGINALS[state] in texts[0] and changed == [True]
    assert ("되살릴 방법이 없음" in shown[0]) == (state == "gone")


# 뺄 수 없으면 묻지도 않음
@pytest.mark.parametrize("fix, told", [
    ({"device_id": None, "source_path": None}, "library 폴더"),
    ({"deleted_at": "어제"}, "이미 책장에서 빠져 있음"),
    ({"id": 5}, "0번 문서는 없음"),
])
def test_뺄_수_없는_문서는_묻지_않음(talk, books, fix, told):
    books.docs[0].update(fix)
    before = dict(books.docs[0])
    shown, texts, changed = talk([[REMOVE]])
    assert shown == [] and changed == [False] and told in texts[0] and books.docs[0] == before


def test_같은_문서를_두_번_허락해도_한_번만_뺌(talk, books):
    shown, texts, changed = talk([[REMOVE, REMOVE]], [True, True])
    assert sorted(changed) == [False, True] and "이미 책장에서 빠져 있음" in " ".join(texts)


def test_둘을_함께_부르면_하나만_허락할_수_있음(talk, note, books):
    other = note.with_name("둘째.md")
    other.write_text("스레드", encoding="utf-8")
    add(other)
    shown, texts, changed = talk([[REMOVE, ("remove_document", {"document_id": 1})]], [False, True])
    assert len(shown) == 2 and changed == [False, True]
    assert [bool(doc["deleted_at"]) for doc in books.docs] == [False, True]


@pytest.mark.parametrize("name, asked", [("find", 0), ("remove", 1)])  # 처음 볼 때 끊김 / 허락받고 빼다가 끊김
def test_DB가_끊기면_못_뺐다고_알려_줌(talk, monkeypatch, name, asked):
    def lost(document_id):
        raise OperationalError("끊김")

    monkeypatch.setattr(documents, name, lost)
    kept = {"seen_docs": [place(0)]}
    shown, texts, changed = talk([[REMOVE]], [True] * asked, kept)
    assert len(shown) == asked and changed == [False] and "연결할 수 없어" in texts[0] and kept["seen_docs"] == [place(0)]


# 어느 쪽을 먼저 불러도 미룸: 목록을 못 보고 고른 번호라서
@pytest.mark.parametrize("calls, at", [([("list_documents", {}), REMOVE], 1), ([REMOVE, ("list_documents", {})], 0)])
def test_목록과_함께_부른_빼기는_미룸(talk, books, monkeypatch, calls, at):
    monkeypatch.setattr(documents, "list_page", lambda *args: None)
    shown, texts, changed = talk([calls])
    assert shown == [] and texts[at] == tools.WAIT_TEXT and books.docs[0]["deleted_at"] is None


# 뺀 문서는 다음 질문에 남지 않음: 읽던 곳, 앞에서 본 것, 이번에 저절로 찾은 것. 대답을 못 했어도 마찬가지
@pytest.mark.parametrize("last", [AIMessage("끝"), CUT])
def test_뺀_문서는_기억할_상태에서도_지움(talk, monkeypatch, last):
    monkeypatch.setattr(chat.docs_search, "next_places", lambda found: [{**place(0), "similarity": 0.9}])
    reading = {"document_id": 0, "path": "0.md", "next": 1, "total": 3, "stamp": 1}
    kept = {"reading": reading, "seen_docs": [place(0), place(7)]}
    talk([[REMOVE]], [True], kept, last)
    assert not kept.get("reading") and kept["seen_docs"] == [place(7)]
    assert "0.md" in talk.prompts[0] and "0.md" not in talk.prompts[1] and "문서 7" in talk.prompts[1]


def test_거절하거나_다른_문서를_빼면_읽던_곳이_남음(talk):
    reading = {"document_id": 7, "path": "7.md", "next": 1, "total": 3, "stamp": 1}
    kept = {"reading": reading, "seen_docs": [place(0), place(7)]}
    talk([[REMOVE]], [False], kept)
    assert (kept["reading"], kept["seen_docs"]) == (reading, [place(0), place(7)])
    talk([[REMOVE]], [True], kept)
    assert (kept["reading"], kept["seen_docs"]) == (reading, [place(7)])


def test_둘을_함께_빼면_둘_다_지움(talk, note):
    other = note.with_name("둘째.md")
    other.write_text("스레드", encoding="utf-8")
    add(other)
    kept = {"seen_docs": [place(0), place(1), place(7)]}
    talk([[REMOVE, ("remove_document", {"document_id": 1})]], [True, True], kept)
    assert kept["seen_docs"] == [place(7)]


def chunk(number):
    return 1.0, {"document_id": number, "revision": 1, "chunk_index": 0, "path": f"{number}.md", "location": "",
                 "content": f"본문{number}", "similarity": 0.9}


# 저절로 찾은 조각의 본문도, 뺀 바로 뒤에 모델을 다시 부를 때 프롬프트에 없음. 거절하면 남음
@pytest.mark.parametrize("yes", [True, False])
def test_뺀_문서의_본문은_바로_프롬프트에서_빠짐(talk, monkeypatch, yes):
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: ([chunk(0), chunk(7)], True))
    monkeypatch.setattr(documents, "neighbors", lambda chunks: [])
    talk([[REMOVE]], [yes])
    before, after = talk.prompts
    assert "본문0" in before and "본문7" in before
    assert ("본문0" in after) == (not yes) and "본문7" in after


# 1번 문서로 시험함: read_more에서 0은 문서 번호가 아니라 "읽던 것 이어서"라는 뜻
def test_뺀_문서는_이어_읽을_후보로_알려_주지_않음(talk, note):
    other = note.with_name("둘째.md")
    other.write_text("스레드", encoding="utf-8")
    add(other)
    kept = {"seen_docs": [place(1), place(7)]}
    shown, texts, changed = talk([[("remove_document", {"document_id": 1})], [("read_more", {})]], [True], kept)
    assert changed[0] is True and "문서 7" in texts[1] and "문서 1" not in texts[1]
