# 허락 창 시험. 진짜 모델과 DB는 쓰지 않음
from datetime import date

import psycopg
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import chat
import documents
import files
import memory
import schedule
from test_file_tools import NEW, FakeModel

READ = ("read_file", {"number": 1})
FORGET = ("forget", {"fact": "홈서버"})
REMEMBER = ("remember", {"fact": "커피"})
ADD = ("add_schedule", {"day": "2027-01-05", "title": "치과"})


# 새 도구를 만들고 언제 물을지 정하는 것을 잊으면 여기서 실패함
def test_모든_도구에_묻는_때가_정해져_있음():
    assert set(chat.ASK_WHEN) == {tool.name for tool in chat.tools.ALL}
    assert set(chat.ASK_WHEN.values()) <= {"never", "inside", "reading", "always"}


# 도구를 적어 둔 순서대로 부르는 케이와 대화 한 번 → (대답, 물어본 도구들, 실행한 것들). answers: y는 True
@pytest.fixture
def talk(monkeypatch):
    done = []
    shown = []  # 창에 보여 준 내용
    left_memories = {}  # 번호 → 내용. 찾기는 늘 맨 앞의 것을 줌
    monkeypatch.setattr(memory, "find_to_forget", lambda fact: next(iter(left_memories.items()), (None, "지울 기억이 없음")))
    monkeypatch.setattr(memory, "hide", lambda number: done.append(("forget", left_memories.pop(number)))
                        or ("삭제했음", True) if number in left_memories else ("이미 지워진 기억임", False))
    monkeypatch.setattr(memory, "remember", lambda fact: done.append(("remember", fact)) or ("저장했음", True))
    monkeypatch.setattr(memory, "find_to_restore", lambda fact: (7, "등산을 좋아한다"))
    monkeypatch.setattr(memory, "unhide", lambda number: done.append(("restore", number)) or ("복구했음", True))
    monkeypatch.setattr(schedule, "find_to_cancel", lambda number: (number, "치과") if number == 3 else (None, "취소할 일정이 없음"))
    monkeypatch.setattr(schedule, "cancel", lambda number: done.append(("cancel", number)) or ("취소했음", True))
    monkeypatch.setattr(schedule, "add", lambda *args: done.append(("add", args[1])) or ("저장했음", True))
    monkeypatch.setattr(files, "read", lambda path, start=0, stamp=None: done.append(("read", path)) or {
        "status": "ok", "parts": [("", "글")], "next": None, "total": 1, "stamp": [1, 1], "changed": False})
    monkeypatch.setattr(chat, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: ([], True))
    monkeypatch.setattr(chat, "build_system", lambda *args: "시스템")

    def run(rounds, answers=(), ask=None, memories=("홈서버", "남동생"), last=AIMessage("끝")):
        replies = [AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{i}-{j}"}
                                             for j, (name, args) in enumerate(calls)])
                   for i, calls in enumerate(rounds)] + [last]
        monkeypatch.setattr(chat, "create_agent", lambda model, **settings: create_agent(
            FakeModel(messages=iter(replies)), **settings))
        asked, left = [], list(answers)
        shown.clear()

        def answer(call):
            asked.append(call["name"])
            shown.append(call.get("show"))
            return {"type": "approve"} if left.pop(0) else {"type": "reject", "message": chat.REFUSED}

        done.clear()
        left_memories.clear()
        left_memories.update(enumerate(memories, start=1))
        messages = []
        reply = chat.chat(chat.create_kei_agent(), messages, "질문", {"found_files": [NEW]}, ask or answer)
        assert not chat.WAITING.storage  # 멈춘 자리가 메모리에 남지 않음
        return reply, asked, list(done), messages
    run.shown = shown
    return run


def test_지우기는_파일을_안_읽어도_물음(talk):
    assert talk([[FORGET]], [False])[:3] == ("끝", ["forget"], [])
    assert talk([[FORGET]], [True])[:3] == ("끝", ["forget"], [("forget", "홈서버")])  # 딱 한 번


def test_저장은_파일을_읽을_때만_물음(talk):
    assert talk([[REMEMBER]])[1:3] == ([], [("remember", "커피")])
    assert talk([[READ], [REMEMBER]], [False])[1:3] == (["remember"], [("read", NEW["path"])])
    assert talk([[READ, REMEMBER]], [False])[1:3] == (["remember"], [("read", NEW["path"])])  # 함께 불러도, 읽기는 한 번


def test_책장_문서를_이어_읽어도_저장은_물음(talk):  # 문서 번호가 틀려 못 읽었어도 물음
    assert talk([[("read_more", {"document_id": 11})], [REMEMBER]], [False])[1:3] == (["remember"], [])


def test_여러_개면_하나만_허락할_수_있음(talk):
    reply, asked, done, messages = talk([[FORGET, REMEMBER, READ, ADD]], [False, True, False])
    assert (reply, asked) == ("끝", ["forget", "remember", "add_schedule"])
    assert done == [("read", NEW["path"]), ("remember", "커피")]


def test_거절해도_다시_부르면_또_물음(talk):
    assert talk([[FORGET], [FORGET]], [False, False])[1:3] == (["forget", "forget"], [])


def test_허락해도_모델_부르기_제한은_이어서_셈(talk):
    reply, asked, done, messages = talk([[FORGET]] * 9, [True] * 9)
    assert reply is None and len(asked) <= chat.MAX_ROUNDS
    assert messages[-1]["role"] == "tool"  # 대답은 없어도 한 일은 기록에 남음


def test_묻는_동안_끄면_실행하지_않음(talk):
    def power_off(call):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        talk([[FORGET]], ask=power_off)
    assert not chat.WAITING.storage


def test_거절한_도구는_이미_실행됐다고_하지_않음(talk, capsys):
    talk([[FORGET]] * 9, [True] + [False] * 8)
    assert capsys.readouterr().out.count("이미 실행된 도구") == 1


@pytest.mark.parametrize("typed, kind", [("y", "approve"), ("Y ", "approve"), ("ㅛ", "approve"),
                                         ("n", "reject"), ("", "reject"), ("고마워", "reject")])
def test_y만_허락임(monkeypatch, typed, kind):
    monkeypatch.setattr("builtins.input", lambda prompt: typed)
    assert chat.ask_in_terminal({"name": "forget", "args": {}})["type"] == kind


def test_찾은_기억을_보여_주고_그것만_지움(talk):
    reply, asked, done, messages = talk([[FORGET, FORGET]], [True, True])
    assert talk.shown == ["홈서버", "홈서버"]
    assert done == [("forget", "홈서버")]  # 둘째가 보여 준 적 없는 남동생을 지우지 않음


def test_첫째만_거절해도_둘째는_보여_준_것을_지움(talk):
    assert talk([[FORGET, FORGET]], [False, True])[2] == [("forget", "홈서버")]


def test_되살리기도_찾은_기억을_보여_주고_물음(talk):
    restore = ("restore", {"fact": "등산"})
    assert talk([[restore]], [False])[1:3] == (["restore"], [])
    assert talk([[restore]], [True])[1:3] == (["restore"], [("restore", 7)])
    assert talk.shown == ["등산을 좋아한다"]


def test_일정_취소도_내용을_보여_주고_물음(talk):
    cancel = ("cancel_schedule", {"schedule_id": 3})
    assert talk([[cancel]], [False])[1:3] == (["cancel_schedule"], [])
    assert talk([[cancel]], [True])[1:3] == (["cancel_schedule"], [("cancel", 3)])
    assert talk.shown == ["치과"]
    assert talk([[("cancel_schedule", {"schedule_id": 9})]])[1:3] == ([], [])  # 없는 번호는 묻지 않음


def test_늘_묻기로_바꾸면_저장도_물음(talk, monkeypatch):
    monkeypatch.setitem(chat.ASK_WHEN, "remember", "always")
    assert talk([[REMEMBER, FORGET]], [False, False])[1:3] == (["remember", "forget"], [])  # forget은 한 번만 물음


def test_지울_것이_없으면_묻지_않음(talk):
    assert talk([[FORGET]], memories=())[:3] == ("끝", [], [])


def test_바뀐_것이_없으면_없다고_보여_줌(talk, capsys):
    talk([])
    assert "바뀐 것 없음" in capsys.readouterr().out
    talk([[FORGET]], [True])
    out = capsys.readouterr().out
    assert "[기억·일정·책장] forget -> 삭제했음" in out and "바뀐 것 없음" not in out


def test_바뀐_것이_없으면_이미_실행됐다고_하지_않음(talk, capsys):
    talk([[FORGET]] * 9, memories=())  # 지울 기억이 없음 → 모델만 6번 부르고 멈춤
    assert "이미 실행된 도구" not in capsys.readouterr().out


@pytest.mark.parametrize("call, find", [
    (FORGET, (memory, "find_to_forget")),
    (("restore", {"fact": "등산"}), (memory, "find_to_restore")),
    (("cancel_schedule", {"schedule_id": 9}), (schedule, "find_to_cancel"))])
def test_못_찾으면_까닭을_그대로_케이에게_줌(talk, monkeypatch, call, find):
    monkeypatch.setattr(*find, lambda value: (None, "그런 것이 없음"))
    messages = talk([[call]])[3]
    assert [m["content"] for m in messages if m["role"] == "tool"] == ["그런 것이 없음"]  # "오류: ..."가 아님


def test_읽기_도구가_붙인_값은_바뀐_것으로_보지_않음(capsys):
    done = [("find_files", {"total": 2}), ("forget", False), ("forget", True)]
    chat.warn_done_tools({"messages": [HumanMessage("질문")] + [
        ToolMessage("결과", name=name, artifact=artifact, tool_call_id="1") for name, artifact in done]})
    assert capsys.readouterr().out.count("이미 실행된 도구") == 1


# DB 대신 정해 둔 한 줄(row)을 주는 가짜 연결. row가 오류면 그 오류를 냄
class FakeDB:
    def __init__(self, *rows):
        self.rows = list(rows)

    def cursor(self, **settings):
        return self

    def execute(self, *args):
        return self

    def fetchone(self):
        row = self.rows.pop(0)
        if isinstance(row, Exception):
            raise row
        return row


PLAN = {"id": 3, "day": date(2099, 1, 5), "start_time": None, "title": "치과", "note": None}
LOST = psycopg.OperationalError()


# rows: 가짜 DB가 차례로 줄 답. None이면 DB에 연결 안 됨
@pytest.mark.parametrize("module, run, rows, changed", [
    (memory, lambda: memory.remember("커피"), [(True,)], True),
    (memory, lambda: memory.remember("커피"), [(False,)], False),  # 이미 있음
    (memory, lambda: memory.remember("커피"), [LOST], False),
    (memory, lambda: memory.hide(1), [("커피",)], True),
    (memory, lambda: memory.hide(1), [None], False),
    (memory, lambda: memory.hide(1), [LOST], False),
    (memory, lambda: memory.unhide(1), [("커피",)], True),
    (memory, lambda: memory.unhide(1), [None], False),
    (memory, lambda: memory.unhide(1), [psycopg.errors.UniqueViolation()], False),
    (memory, lambda: memory.unhide(1), [LOST], False),
    (schedule, lambda: schedule.add("2099-01-05", "치과"), [None, PLAN], True),
    (schedule, lambda: schedule.add("2099-01-05", "치과"), [PLAN], False),  # 이미 있음
    (schedule, lambda: schedule.add("2099-01-05", "치과"), [LOST], False),
    (schedule, lambda: schedule.add("2099-01-05", "치과"), None, False),
    (schedule, lambda: schedule.add("2000-01-05", "치과"), [], False),  # 지난 날짜
    (schedule, lambda: schedule.add("내일", "치과"), [], False),
    (schedule, lambda: schedule.cancel(3), [PLAN], True),
    (schedule, lambda: schedule.cancel(3), [None], False),
    (schedule, lambda: schedule.cancel(3), [LOST], False),
    (schedule, lambda: schedule.cancel(3), None, False),
])
def test_정말_바뀌었는지를_맞게_돌려줌(monkeypatch, module, run, rows, changed):
    monkeypatch.setattr(module, "DB", None if rows is None else FakeDB(*rows))
    monkeypatch.setattr(memory, "embed_document", lambda text: [0.0])
    text, result = run()
    assert isinstance(text, str) and result is changed


CUT = AIMessage("일정을", response_metadata={"done_reason": "length"})  # 말하다가 끊긴 글


# changed: 도구마다 정말 바뀌었는지
@pytest.mark.parametrize("rounds, answers, changed", [
    ([[ADD]], [], [True]),  # 저장함
    ([[FORGET]], [False], [False]),  # 거절함
    ([[ADD, FORGET]], [False], [True, False]),  # 둘 중 하나만 됨
])
def test_대답을_못_해도_도구가_한_일은_기록에_남음(talk, rounds, answers, changed):
    reply, asked, done, messages = talk(rounds, answers, last=CUT)
    results = [m for m in messages if m["role"] == "tool"]
    calls = [call["id"] for m in messages for call in m.get("tool_calls", [])]
    assert reply is None and messages[0]["content"] == "질문"
    assert calls == [m["tool_call_id"] for m in results]  # 부탁과 결과의 짝이 맞음
    assert [m["artifact"] for m in results] == changed
    assert messages[-1]["role"] == "tool"  # 끊긴 글은 안 남음


def test_읽기만_하고_대답을_못_하면_기록이_없음(talk):
    reply, asked, done, messages = talk([[READ]], last=CUT)
    assert reply is None and messages == []


# 검색으로 찾은 조각 하나. source가 None이면 출처를 모르는 조각
def chunk(source, number=11):
    return 1.0, {"document_id": number, "revision": 1, "chunk_index": 0, "path": "글.md", "location": "", "content": "글",
                 **({"source": source} if source else {})}


SEARCH = ("search_documents", {"query": "글"})
FOUND = [([chunk("device")], True), ([chunk("library"), chunk("device", 12)], True), ([chunk(None)], True),
         ([chunk("library")], False), ([chunk(None, None)], False), ([], False)]  # 번호가 None이면 README


@pytest.mark.parametrize("found, asks", FOUND)
def test_저절로_찾은_PC_문서가_있으면_저장을_물음(talk, monkeypatch, found, asks):
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: (found, True))
    assert talk([[REMEMBER, ADD]], [False, False])[1] == (["remember", "add_schedule"] if asks else [])


# 저절로 찾은 것은 없고, 케이가 도구로 찾음. 뒤에 library만 다시 찾아도 이미 본 글은 남아 있음
@pytest.mark.parametrize("found, asks", FOUND)
def test_도구로_찾은_PC_문서가_있으면_저장을_물음(talk, monkeypatch, found, asks):
    results = iter([[], found, [chunk("library")]])
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: (next(results), True))
    monkeypatch.setattr(chat.tools, "embed_query", lambda text: [0.0])
    assert talk([[SEARCH], [SEARCH], [REMEMBER]], [False])[1] == (["remember"] if asks else [])


def test_PC_문서를_빼도_이미_본_글이라_저장을_물음(talk, monkeypatch):
    doc = {"id": 11, "path": "글.md", "device_id": "다른 기기", "source_path": "C:/글.md", "deleted_at": None}
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: ([chunk("device")], True))
    monkeypatch.setattr(documents, "find", lambda number: doc)
    monkeypatch.setattr(documents, "remove", lambda number: True)
    asked, done = talk([[("remove_document", {"document_id": 11})], [REMEMBER]], [True, False])[1:3]
    assert asked == ["remove_document", "remember"] and done == []


def test_왜_묻는지_보여_줌(monkeypatch, capsys, talk):
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    talk([[READ], [REMEMBER]], ask=chat.ask_in_terminal)
    assert f"[까닭] {chat.ASK_REASON}" in capsys.readouterr().out
    talk([[FORGET]], ask=chat.ask_in_terminal)
    assert "[까닭]" not in capsys.readouterr().out  # 늘 묻는 도구
