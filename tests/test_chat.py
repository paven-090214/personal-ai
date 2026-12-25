# chat.py 시험. 진짜 모델과 DB는 쓰지 않음
from langchain_core.messages import AIMessage, HumanMessage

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
    assert kept == {"found_files": ["옛 목록"]}


def test_다_말한_대답은_기록에_남음():
    messages, kept = [], {}
    done = AIMessage("읽었어요.", response_metadata={"done_reason": "stop"})
    assert chat.chat(FakeAgent(done), messages, "질문", kept) == "읽었어요."
    assert [m["content"] for m in messages] == ["질문", "읽었어요."]
    assert kept == {"found_files": ["새 목록"]}


def test_케이가_만드는_글에는_한도가_있음(monkeypatch):
    monkeypatch.setattr(chat, "create_agent", lambda model, **settings: model)  # 에이전트 대신 모델을 그대로 돌려줌
    assert chat.create_kei_agent().num_predict == chat.MAX_TOKENS