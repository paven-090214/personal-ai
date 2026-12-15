import json
from pathlib import Path

# psycopg : 예시로 JSP의 mySQL Driver
import psycopg

from embedding_test import get_embedding

# 홈서버 DB에 로그인해서 연결을 열고, 아래 작업이 끝나면 알아서 닫아라
with psycopg.connect(host="127.0.0.1", port=15433, dbname="personal_ai", user="ai") as conn:

    # 1. 넣기
    facts = json.loads(Path(__file__).with_name("memory.json").read_text(encoding="utf-8"))
    # Python이 Ollama에게 임베딩을 만들어 달라고 부탁, DB에 삽입
    # (python)바이트로 변경 후 전달 -> (ollama) 문자열로 변경 -> 임베딩 -> 바이트로 변경 -> (python) 받아서 db에 처리
    for fact in facts:
        # 임베딩 할 필요 있는지 판별 (중복 검사) + Ollama 요청 시간 절약
        exists = conn.execute("SELECT 1 FROM memories WHERE content = %s", (fact,)).fetchone()
        if exists:
            continue  # 이미 있으면 임베딩하지 않음
        conn.execute(
            "INSERT INTO memories (content, embedding) VALUES (%s, %s::vector)",
            (fact, str(get_embedding(fact))),
        )
    print("저장 개수:", conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    # 2. 찾기
    query = "내 그래픽카드로 몇 B 모델까지 돌릴 수 있어?"
    q = str(get_embedding(query))
    rows = conn.execute(
        """
        SELECT content, 1 - (embedding <=> %s::vector) AS score
        FROM memories
        ORDER BY embedding <=> %s::vector
        LIMIT 3
        """,
        (q, q), # SQL 안의 빈칸 두 개에 둘 다 질문 벡터를 넣어라
    ).fetchall() # .fetchall(): 결과를 전부 받기
    for content, score in rows:
        print(round(score, 3), content)