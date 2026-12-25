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

OLD = {"device_id": "main", "path": "C:/옛것.md"}  # 앞에서 찾아 둔 파일
NEW = {"device_id": "main", "path": "C:/새것.md"}  # 이번에 찾은 파일
READING = {**OLD, "next": 4, "total": 20}  # OLD를 4번째 조각까지 읽음
NOT_FOUND = {"files": [], "total": 0, "waiting": [], "failed": [], "missed": 0}  # files.find가 못 찾았을 때의 결과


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

    def fake_read(path, start=0):
        done.append((path, start))
        return {"status": "ok", "parts": [("", "글")], "next": start + 4, "total": 20}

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
    monkeypatch.setattr(files, "read", lambda path, start=0: {"status": status})


def test_새_파일에_연결이_안_되면_그_파일을_기억함(monkeypatch):
    fail_reading(monkeypatch, "offline")
    state = run([[("read_file", {"number": 1})]], found_files=[NEW], reading=READING)
    assert state["reading"] == {**NEW, "next": 0, "total": None}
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