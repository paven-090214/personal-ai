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


# 책장 문서 하나와 이어 읽을 곳
def place(document_id, following):
    return {"document_id": document_id, "revision": 1, "path": f"{document_id}.pdf", "next": following}


# 저절로 찾은 자리. 의미 점수가 붙음
def found(document_id, following, similarity):
    return {**place(document_id, following), "similarity": similarity}


# 점수가 낮아 뒤에 둔 자리
def weak(document_id, following, similarity):
    return {**found(document_id, following, similarity), "weak": True}


# new: 이번 질문으로 찾은 것 → 다음 질문까지 남는 것 (앞에서 11번 문서를 15까지, 21번 문서를 6까지 봤음)
@pytest.mark.parametrize("new, reply, left", [
    ([found(21, 9, 0.4)], "대답", [found(21, 9, 0.4), place(11, 15)]),  # 점수가 높으면 앞에, 새 자리로
    ([found(21, 9, 0.39)], "대답", [place(11, 15), place(21, 6)]),  # 낮으면 순서도 자리도 그대로
    ([found(17, 3, 0.3), found(15, 4, 0.5)], "대답", [found(15, 4, 0.5), place(11, 15), place(21, 6), weak(17, 3, 0.3)]),  # 섞여 있으면 나눔
    ([], "고마워요", [place(11, 15), place(21, 6)]),  # 못 찾았으면 그대로
    ([place(11, 5)], "", [place(11, 15), place(21, 6)]),  # 대답을 못 했으면 그대로
    ([found(n, 1, 0.5) for n in range(1, 5)], "대답", [*(found(n, 1, 0.5) for n in range(1, 5)), place(11, 15)]),  # 5개까지만
])
def test_찾아본_책장_문서는_대답한_뒤에_기억함(new, reply, left):
    class Agent:
        def stream(self, state, **kwargs):
            yield {**state, "messages": [HumanMessage("질문"), AIMessage(reply)], "new_docs": new}

    kept = {"seen_docs": [place(11, 15), place(21, 6)]}
    chat.chat(Agent(), [], "질문", kept)
    assert kept == {"seen_docs": left}


# 질문마다 저절로 찾은 것(turns)만 다른 긴 대화. tool은 마지막 질문에서 도구로 옮긴 자리
def talk(kept, turns, tool=()):
    for i, new in enumerate(turns):
        moved = tool if i == len(turns) - 1 else ()

        class Agent:
            def stream(self, state, **kwargs):
                seen = chat.add_places(state.get("seen_docs") or [], list(moved))
                yield {**state, "messages": [HumanMessage("질문"), AIMessage("대답")], "new_docs": new,
                       "seen_docs": seen, "moved_docs": [p["document_id"] for p in moved]}

        chat.chat(Agent(), [], "질문", kept)
    return [(p["document_id"], p["next"]) for p in kept["seen_docs"]]


HEAP = [found(15, 4, 0.56), found(11, 14, 0.61), found(21, 6, 0.53)]  # 선생님 대화에서 진짜로 나온 값
OTHER_DOCS = [found(14, 50, 0.38), found(17, 10, 0.34)]  # "출처가 어디야?"로 나온 상관없는 문서


def test_상관없는_말이_이어져도_보던_문서가_앞에_남음():
    turns = [HEAP, OTHER_DOCS, [found(10, 13, 0.34)], [found(12, 38, 0.33)], [found(1, 8, 0.39)]]
    assert talk({}, turns)[:3] == [(15, 4), (11, 14), (21, 6)]


def test_점수가_낮은_것끼리는_새로_찾은_것이_앞():  # kpl: 맞는 문서지만 0.30
    assert talk({}, [HEAP, OTHER_DOCS, [found(17, 48, 0.3)]]) == [(15, 4), (11, 14), (21, 6), (17, 48), (14, 50)]


def test_뒤에_둔_문서도_도구로_읽으면_앞으로_오고_자리를_지킴():
    kept = {}
    assert talk(kept, [HEAP, OTHER_DOCS], tool=[place(17, 20)])[0] == (17, 20)
    assert (17, 20) in talk(kept, [[found(17, 48, 0.3)]])  # 다음 질문에서 점수 낮게 또 찾아도


def test_저절로_찾은_것은_지금_읽는_것을_안_바꿈():
    kept = {"reading": {"document_id": 11, "next": 15}}
    talk(kept, [[found(11, 5, 0.6)]])
    assert kept["reading"] == {"document_id": 11, "next": 15}


def test_질문으로_찾은_책장_문서를_상태에_넣음(monkeypatch):
    chunk = {"document_id": 11, "revision": 1, "chunk_index": 13, "path": "11.pdf", "location": "9쪽", "content": "글"}
    monkeypatch.setattr(chat, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(chat.docs_search, "search_docs", lambda query, vector: ([(1.0, chunk)], True))
    monkeypatch.setattr(chat.documents, "neighbors", lambda chunks: [])
    state = chat.prepare_question.before_agent({"messages": [HumanMessage("질문")]}, None)
    assert state["new_docs"] == [{**place(11, 14), "location": "9쪽", "similarity": 0}]


def test_프롬프트에는_앞에서_본_문서와_새로_찾은_문서가_나뉘어_한_번씩_나옴():
    seen = {**place(11, 15), "location": "9쪽"}
    text = chat.shelf_text({"seen_docs": [seen], "new_docs": [place(11, 5), place(21, 6)]})
    before, after = text.split("# 이번 질문으로 저절로 찾은 책장 문서")
    assert "문서 11: 11.pdf (본 곳: 9쪽)" in before and "문서 21" not in before
    assert "문서 21: 21.pdf" in after and "문서 11" not in after
    assert chat.shelf_text({}) == ""


def test_케이가_도구로_옮긴_자리는_저절로_찾은_자리에_덮이지_않음():
    class Agent:  # 11번은 도구로 15까지 읽음. 저절로 찾은 것은 11번의 5와 21번의 6
        def stream(self, state, **kwargs):
            yield {"messages": [HumanMessage("질문"), AIMessage("대답")], "seen_docs": [place(11, 15)],
                   "new_docs": [found(11, 5, 0.5), found(21, 6, 0.5)], "moved_docs": [11]}

    kept = {}
    chat.chat(Agent(), [], "질문", kept)
    assert kept == {"seen_docs": [place(11, 15), found(21, 6, 0.5)]}