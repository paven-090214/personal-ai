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

# 벡터 크기 구하기
def norm(v):
    return math.sqrt(sum(x ** 2 for x in v))

# 벡터 내적
def dot(a, b):
    if len(a) != len(b):
        raise ValueError("차원이 다릅니다.")

    return sum(x * y for x, y in zip(a, b))

# L2 정규화
def normalize(v):
    magnitude = norm(v)

    if magnitude == 0:
        raise ValueError("영벡터입니다.")

    return [x / magnitude for x in v]

# 코사인 유사도 계산
def cosine_similarity(a, b):
    denominator = norm(a) * norm(b)

    if denominator == 0:
        raise ValueError("영벡터입니다.")

    return dot(a, b) / denominator

documents = [
    "나는 파이썬을 공부하고 있다.",
    "파이썬은 프로그래밍 언어이다.",
    "자바로 백엔드 서버를 개발한다.",
    "오늘 저녁은 치킨을 먹었다.",
    "나는 귤을 좋아해",
    "우리 집 강아지 이름은 미르야",
    "오늘 GPU 온도가 80도까지 올라갔어",
    "나는 로컬 LLM을 개발하고 있다.",
    "12월 14일에 실버 팰리스라는 게임이 출시했어 재밌더라"
]

query = ""

# 1. 인덱싱: 문서를 미리 벡터로 (처음에 한 번)
def build_index(documents):
    index = []
    for doc in documents:
        vector = get_embedding(doc)  # (문서, 벡터)를 index에 추가
        index.append((doc, vector))
    return index

# 2. 검색: 질문만 벡터로 바꿔서 비교 (질문할 때마다)
def top_k_search(query, index, k=3, threshold=0.5):
    query_vector = get_embedding(query)

    results = []
    for doc, doc_vector in index:
        score = cosine_similarity(query_vector, doc_vector)
        if threshold is None or score >= threshold:
            results.append((score, doc))

    results.sort(reverse=True)
    return results[:k]

if __name__ == "__main__":
    index = build_index(documents)  # 한 번만

    print("질문 : " + query)

    for score, doc in top_k_search(query, index):
        print(round(score, 3), doc)