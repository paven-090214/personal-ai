import json
import urllib.request

OLLAMA = "http://127.0.0.1:11434"  # Ollama 주소. 다른 PC로 옮기면 여기만 바꿈
CHAT_MODEL = "gemma4:12b"          # 대화, 생활에 쓰는 모델
EMBED_MODEL = "embeddinggemma"     # 임베딩 모델
LAST_USAGE = {}  # 마지막 chat 요청의 토큰 수 (확인용): prompt = 읽은 양, answer = 만든 양

# Ollama의 path로 body를 보내고, 받은 답을 딕셔너리로 돌려줌
def post(path, body, timeout=120):
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.load(res)


# 대화 모델에게 messages를 보내고 답 메시지(딕셔너리)를 돌려줌
# settings: tools, format, options, think처럼 요청마다 다른 설정
# 함수를 정의할 때: llm.chat(m, tools=TOOLS, think=True)처럼 이름을 붙여 넘긴 값들을 {"tools": TOOLS, "think": True} 딕셔너리로 모아 받음
# 딕셔너리 안에서: {..., **settings}는 그 딕셔너리를 펼쳐서 붙임
def chat(messages, **settings):
    body = {"model": CHAT_MODEL, "messages": messages, "stream": False, **settings}
    res = post("/api/chat", body)
    LAST_USAGE["prompt"] = res.get("prompt_eval_count")
    LAST_USAGE["answer"] = res.get("eval_count")
    return res["message"]


# 글을 임베딩 벡터(숫자 목록)로 바꿈
def embed(text):
    return post("/api/embed", {"model": EMBED_MODEL, "input": text})["embeddings"][0]