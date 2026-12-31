# 책장에 넣는 도구(index_file)와 허락 창 시험. 파일은 임시 폴더의 진짜 파일, 모델과 책장 DB와 임베딩은 가짜
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from psycopg import OperationalError

import chat
import documents
import files
import tools
from test_file_tools import NOT_FOUND, FakeModel
from test_shelf import add, books, note  # noqa: F401 (books와 note는 pytest가 이름으로 찾아 씀)

INDEX = ("index_file", {"number": 1})


def pc(path):
    return {"device_id": files.DEVICE_ID, "path": str(path)}


# 도구를 적어 둔 순서대로 부르는 케이와 대화 한 번 → (창에 보여 준 글들, 도구 결과 글들, 정말 바뀌었는지들)
# answers: 창마다 y는 True. 함수를 넣으면 묻는 동안 그 함수를 실행하고 y
@pytest.fixture
def talk(monkeypatch, note):
    monkeypatch.setattr(chat, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: ([], True))
    monkeypatch.setattr(chat, "build_system", lambda *args: "시스템")

    def run(rounds, answers=(), **kept):
        replies = [AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{i}-{j}"}
                                             for j, (name, args) in enumerate(calls)])
                   for i, calls in enumerate(rounds)] + [AIMessage("끝")]
        monkeypatch.setattr(chat, "create_agent", lambda model, **settings: create_agent(
            FakeModel(messages=iter(replies)), **settings))
        shown, left, messages = [], list(answers), []

        def answer(call):
            shown.append(call["show"])
            said = left.pop(0)
            if callable(said):
                said()
            return {"type": "approve"} if said else {"type": "reject", "message": chat.REFUSED}

        assert chat.chat(chat.create_kei_agent(), messages, "질문", kept or {"found_files": [pc(note)]}, answer) == "끝"
        results = [m for m in messages if m["role"] == "tool"]
        return shown, [m["content"] for m in results], [m["artifact"] for m in results]
    return run


def test_허락해야만_넣음(talk, note, books):
    shown, texts, changed = talk([[INDEX]], [False])
    assert str(note) in shown[0] and "새로 넣기" in shown[0] and files.DEVICE_NAME in shown[0]
    assert books.docs == [] and changed == [False] and "책장에 넣었음" not in texts[0]
    shown, texts, changed = talk([[INDEX]], [True])
    assert len(books.docs) == len(shown) == 1 and changed == [True] and "책장에 넣었음" in texts[0]


def test_이미_있으면_묻지_않음(talk, note):
    add(note)
    shown, texts, changed = talk([[INDEX]])
    assert shown == [] and changed == [False] and "이미 책장에 있고" in texts[0]


def test_할_일을_창에_보여_줌(talk, note, books):
    add(note)
    books.docs[0]["deleted_at"] = "뺌"
    assert "되살리기" in talk([[INDEX]], [False])[0][0]
    note.write_text("스레드", encoding="utf-8")
    assert "다시 넣기" in talk([[INDEX]], [False])[0][0]


def test_묻는_동안_파일이_바뀌면_넣지_않음(talk, note, books):
    shown, texts, changed = talk([[INDEX]], [lambda: note.write_text("몰래 바꿈", encoding="utf-8")])
    assert books.docs == [] and changed == [False] and "파일이 바뀜" in texts[0]


def test_찾기와_함께_부르면_미룸(talk, note, books, monkeypatch):
    monkeypatch.setattr(files, "find", lambda *args, **kwargs: NOT_FOUND)
    shown, texts, changed = talk([[("find_files", {"query": "없는파일"}), INDEX]])
    assert shown == [] and texts[1] == tools.WAIT_TEXT and books.docs == []


def test_둘을_함께_부르면_하나만_허락할_수_있음(talk, note, books):
    other = note.with_name("둘째.md")
    other.write_text("스레드", encoding="utf-8")
    shown, texts, changed = talk([[INDEX, ("index_file", {"number": 2})]], [False, True],
                                 found_files=[pc(note), pc(other)])
    assert len(shown) == 2 and changed == [False, True]
    assert [doc["source_path"] for doc in books.docs] == [str(other)]


def test_내용이_같은_둘을_모두_허락해도_하나만_들어감(talk, note, books):
    copy = note.parent.parent / "백업" / "Note.md"
    copy.write_bytes(note.read_bytes())
    texts = talk([[INDEX, ("index_file", {"number": 2})]], [True, True], found_files=[pc(note), pc(copy)])[1]
    assert len(books.docs) == 1 and "내용이 똑같은 문서" in texts[1]


def test_0번은_읽던_파일(talk, note, books):
    zero = ("index_file", {"number": 0})
    reading = {"next": 1, "total": 1, "stamp": None}
    shown, texts, changed = talk([[zero]], [True], reading={**pc(note), **reading})
    assert changed == [True] and len(books.docs) == 1
    assert "번호는 1부터" in talk([[zero]])[1][0]  # 읽던 파일이 없음


def test_조건이_다른_후보는_고르기_전에_넣지_않음(talk, note, books):
    shown, texts, changed = talk([[INDEX]], found_files=[pc(note)], dropped=["날짜"])
    assert shown == [] and "아직 넣지 않음" in texts[0]


# 처음 볼 때 끊김 / 허락받고 저장하다 끊김
@pytest.mark.parametrize("name, asked", [("find_source", 0), ("save", 1)])
def test_DB가_끊기면_못_넣었다고_알려_줌(talk, books, monkeypatch, name, asked):
    def lost(*args, **kwargs):
        raise OperationalError("끊김")

    monkeypatch.setattr(documents, name, lost)
    shown, texts, changed = talk([[INDEX]], [True] * asked)
    assert len(shown) == asked and changed == [False] and books.docs == []
    assert "책장 DB에 연결할 수 없어" in texts[0]


@pytest.mark.skipif(files.os.name != "nt", reason="정션은 윈도우에만 있음")
def test_묻는_동안_다른_파일로_이어지면_넣지_않음(talk, note, books, tmp_path):
    from _winapi import CreateJunction
    other = tmp_path / "백업" / "Note.md"
    other.write_bytes(note.read_bytes())  # 내용이 같아서 지문으로는 구별이 안 됨
    door = tmp_path / "지금"
    CreateJunction(str(note.parent), str(door))

    def swap():
        door.rmdir()
        CreateJunction(str(other.parent), str(door))

    shown, texts, changed = talk([[INDEX]], [swap], found_files=[pc(door / "Note.md")])
    assert str(note) in shown[0] and books.docs == [] and changed == [False]


# 책장에서 읽던 문서를 다시 넣어 달라고 함: 원본을 보고 바뀌었는지 말해야 함
def test_0번이_책장_문서면_원본을_확인함(talk, note, books):
    add(note)
    zero = [[("index_file", {"number": 0})]]
    reading = {"document_id": 0, "path": "운영체제/Note.md", "next": 1, "total": 1, "stamp": 1}
    shown, texts, changed = talk(zero, reading=reading)
    assert shown == [] and "이미 책장에 있고" in texts[0]
    note.write_text("스레드", encoding="utf-8")
    shown, texts, changed = talk(zero, [True], reading=reading)
    assert "다시 넣기" in shown[0] and changed == [True] and books.docs[0]["chunks"] == [("", "스레드")]
    books.docs[0]["device_id"] = "노트북"
    shown, texts, changed = talk(zero, reading=reading)
    assert shown == [] and "다른 기기" in texts[0]
