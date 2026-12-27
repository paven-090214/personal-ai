import pytest
# chat.py 시험. 진짜 모델과 DB는 쓰지 않음
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import chat


# 가짜 에이전트: 무엇을 묻든 적어 둔 대답(reply)을 내놓음. 파일도 하나 찾은 것으로 함
class FakeAgent:
    def __init__(self, reply):
        self.reply = reply

    def stream(self, state, **kwargs):
        yield {"messages": [HumanMessage("질문"), self.reply], "found_files": ["새 목록"]}


def test_끊긴_글은_대답도_기록도_아님():
    messages, kept = [], {"found_files": ["옛 목록"]}
    cut = AIMessage("다시 읽어 드릴게요.", response_metadata={"done_reason": "length"})
    assert chat.chat(FakeAgent(cut), messages, "질문", kept) is None
    assert messages == []
    assert kept == {}  # 선생님이 못 들은 새 목록을 찾았으므로, 옛 목록도 비움


def test_다_말한_대답은_기록에_남음():
    messages, kept = [], {}
    done = AIMessage("읽었어요.", response_metadata={"done_reason": "stop"})
    assert chat.chat(FakeAgent(done), messages, "질문", kept) == "읽었어요."
    assert [m["content"] for m in messages] == ["질문", "읽었어요."]
    assert kept == {"found_files": ["새 목록"]}


def test_케이가_만드는_글에는_한도가_있음(monkeypatch):
    monkeypatch.setattr(chat, "create_agent", lambda model, **settings: model)  # 에이전트 대신 모델을 그대로 돌려줌
    assert chat.create_kei_agent().num_predict == chat.MAX_TOKENS


MESSAGES = [{"role": "user", "content": "과제 읽어 줘"}, {"role": "assistant", "content": "읽었어요."}]
KEPT = {"found_files": [{"device_id": "main", "path": "C:/과제.md"}],
        "reading": {"device_id": "main", "path": "C:/과제.md", "next": 4, "total": 20, "stamp": [1, 10]}}


# 저장하는 곳을 임시 폴더로 바꾸고, 대화 기록과 상태를 한 번 저장해 둠
@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "HISTORY", tmp_path / "history.json")
    monkeypatch.setattr(chat, "STATE", tmp_path / "history_state.json")
    chat.save_history(MESSAGES)
    chat.save_state(MESSAGES, KEPT)


def test_껐다_켜도_찾은_목록과_읽던_곳이_그대로임(saved):
    assert chat.load_history() == MESSAGES
    assert chat.load_state(chat.load_history()) == KEPT


def test_대화_기록이_다르면_빈_상태로_시작함(saved):
    assert chat.load_state([]) == {}  # 기록을 지움
    assert chat.load_state(MESSAGES[:1]) == {}  # 기록을 고침


def test_상태_파일이_없거나_깨지면_빈_상태로_시작함(saved):
    chat.STATE.write_text('{"version": 1, "his', encoding="utf-8")  # 쓰다가 만 것처럼
    assert chat.load_state(MESSAGES) == {}
    chat.STATE.unlink()  # 파일 지우기
    assert chat.load_state(MESSAGES) == {}


def test_저장한_모양이_다르면_빈_상태로_시작함(saved, monkeypatch):
    monkeypatch.setattr(chat, "STATE_VERSION", chat.STATE_VERSION + 1)
    assert chat.load_state(MESSAGES) == {}


def test_쓰다가_꺼져도_원래_기록은_그대로임(saved, monkeypatch):
    def power_off(old, new):
        raise OSError("꺼짐")

    monkeypatch.setattr(chat.os, "replace", power_off)  # 임시 파일을 다 쓰고 이름을 바꾸기 직전에 멈춤
    with pytest.raises(OSError):
        chat.save_history([])
    assert chat.load_history() == MESSAGES


def test_케이를_껐다_켜면_찾은_목록을_이어_받음(saved, monkeypatch):
    given = []  # 케이가 질문마다 받은 found_files

    class Agent(FakeAgent):
        def stream(self, state, **kwargs):
            given.append(state.get("found_files"))
            return super().stream(state, **kwargs)

    monkeypatch.setattr(chat, "init", lambda: None)
    monkeypatch.setattr(chat, "create_kei_agent", lambda: Agent(AIMessage("찾았어요.")))
    for _ in range(2):  # 켜서 하나 묻고 끄기를 두 번
        typed = iter(["질문", "q"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
        chat.main()
    assert given == [KEPT["found_files"], ["새 목록"]]


OTHER = {"device_id": "main", "path": "C:/다른 것.md"}


# 대답을 못 했을 때: 이번에 바뀐 칸 → 다음 질문까지 남는 칸
@pytest.mark.parametrize("changed, left", [
    ({}, {"found_files", "reading"}),  # 파일은 안 건드림
    ({"found_files": [OTHER]}, {"reading"}),  # 다른 파일을 찾음
    ({"reading": {**OTHER, "next": 2}}, {"found_files"}),  # 다른 파일을 읽음
    ({"reading": {**KEPT["reading"], "next": 8}}, {"found_files", "reading"}),  # 같은 파일을 더 읽음
])
def test_못_들은_파일은_비움(changed, left):
    kept = dict(KEPT)
    chat.drop_unheard({**KEPT, **changed}, kept)
    assert kept == {key: KEPT[key] for key in left}  # 남은 것은 옛것 그대로. 읽던 곳도 4번째부터 다시 읽음


def test_대답을_못_하고_껐다_켜도_한_일과_상태가_남음(saved, monkeypatch):
    class Agent:  # 기억을 저장하고 빈 글로 끝남
        def stream(self, state, **kwargs):
            call = {"name": "remember", "args": {"fact": "커피"}, "id": "1"}
            yield {**state, "messages": [HumanMessage("질문"), AIMessage("", tool_calls=[call]),
                                         ToolMessage("저장했음", name="remember", tool_call_id="1", artifact=True), AIMessage("")]}

    monkeypatch.setattr(chat, "init", lambda: None)
    monkeypatch.setattr(chat, "create_kei_agent", Agent)
    typed = iter(["질문", "q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    chat.main()
    messages = chat.load_history()
    assert [m["role"] for m in messages[len(MESSAGES):]] == ["user", "assistant", "tool"]
    assert messages[-1]["artifact"] is True
    assert chat.load_state(messages) == KEPT