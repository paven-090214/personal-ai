from langchain_ollama import ChatOllama, OllamaEmbeddings

OLLAMA = "http://127.0.0.1:11434"  # Ollama 주소. 다른 PC로 옮기면 여기만 바꿈
CHAT_MODEL = "gemma4:12b"          # 대화, 생활에 쓰는 모델
EMBED_MODEL = "embeddinggemma"     # 임베딩 모델
NUM_CTX = 16384  # 모델이 한 번에 읽을 수 있는 토큰 수 (읽는 양 + 만드는 양)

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


# 글을 임베딩 벡터(숫자 목록)로 바꿈. 머리말은 embedding.py가 붙여서 넘김
def embed(text):
    return EMBEDDINGS.embed_query(text)