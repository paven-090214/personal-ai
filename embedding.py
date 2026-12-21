import json
import urllib.request
import math

# 임베딩 벡터 생성
def get_embedding(text):
    body = json.dumps({ # Python 객체를 JSON 문자열로 직렬화
        "model": "embeddinggemma",
        "input": text,
    }).encode() # 글자를 바이트(0~255 숫자)로 바꾸는 작업

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/embed",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req) as res:  # ① 보내고 기다리고 받기
        data = json.load(res)                 # ② 받은 값을 딕셔너리로
                                            # ③ 블록 끝 → 연결 닫기

    return data["embeddings"][0]

# embeddinggemma가 권장하는 머리말
QUERY_PREFIX = "task: search result | query: "
DOCUMENT_PREFIX = "title: none | text: "


# 찾을 때 쓰는 벡터 (질문)
def embed_query(text):
    return get_embedding(QUERY_PREFIX + text)


# 저장할 때 쓰는 벡터 (기억, 문서)
def embed_document(text):
    return get_embedding(DOCUMENT_PREFIX + text)

# 벡터 크기 구하기
def norm(v):
    return math.sqrt(sum(x ** 2 for x in v))

# 벡터 내적
def dot(a, b):
    if len(a) != len(b):
        raise ValueError("차원이 다릅니다.")

    return sum(x * y for x, y in zip(a, b))

# 코사인 유사도 계산
def cosine_similarity(a, b):
    denominator = norm(a) * norm(b)

    if denominator == 0:
        raise ValueError("영벡터입니다.")

    return dot(a, b) / denominator

# 인덱싱: 문서를 미리 벡터로 (처음에 한 번)
def build_index(documents):
    index = []
    for doc in documents:
        vector = embed_document(doc)  # (문서, 벡터)를 index에 추가
        index.append((doc, vector))
    return index

# 유사도가 가장 비슷한 k개 찾기
def top_k_search(query, index, k=3, threshold=0.5):
    query_vector = embed_query(query)

    results = []
    for doc, doc_vector in index:
        score = cosine_similarity(query_vector, doc_vector)
        if threshold is None or score >= threshold:
            results.append((score, doc))

    results.sort(reverse=True)
    return results[:k]