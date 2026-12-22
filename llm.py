import json
import urllib.request

from langchain_ollama import ChatOllama, OllamaEmbeddings

OLLAMA = "http://127.0.0.1:11434"  # Ollama 주소. 다른 PC로 옮기면 여기만 바꿈
CHAT_MODEL = "gemma4:12b"          # 대화, 생활에 쓰는 모델
EMBED_MODEL = "embeddinggemma"     # 임베딩 모델
NUM_CTX = 8192 # 모델이 한 번에 읽을 수 있는 토큰 수 (읽는 양 + 만드는 양)
LAST_USAGE = {}  # 마지막 chat 요청의 토큰 수 (확인용): prompt = 읽은 양, answer = 만든 양

# 임베딩 모델 (LangChain). 한 번 만들어 계속 씀
# timeout: 기본값은 끝없이 기다림이라 120초로 정함 (urllib 때와 같게)
EMBEDDINGS = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA, client_kwargs={"timeout": 120})


# 대화 모델(LangChain)을 만들어 돌려줌. 쓰는 쪽에서 한 번 만들어 계속 씀
# settings: reasoning(생각 켜기), num_predict(답 길이) 등 쓰는 곳마다 다른 설정
# num_ctx는 안 적으면 Ollama 기본값(4096 등)이 쓰여 프롬프트 앞부분이 말없이 잘림 → 기본을 NUM_CTX로
def create_chat_model(**settings):
    settings.setdefault("num_ctx", NUM_CTX)
    return ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA,
        client_kwargs={"timeout": 120},  # 기본은 끝없이 기다림이라 120초로
        **settings,
    )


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


# 글을 임베딩 벡터(숫자 목록)로 바꿈. 머리말은 embedding.py가 붙여서 넘김
def embed(text):
    return EMBEDDINGS.embed_query(text)