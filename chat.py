from migrate import migrate
import os
import psycopg
from dotenv import load_dotenv

import json
import urllib.request

from Chunking_test import chunk_by_heading
from embedding_test import get_embedding, build_index, top_k_search
from datetime import datetime
from pathlib import Path


SYSTEM = {
    "role": "system",
    "content": (Path(__file__).parent / "docs" / "persona.md").read_text(encoding="utf-8") + """
# 도구
- 계산은 아무리 쉬워도 직접 하지 말고 반드시 calculate 도구를 쓴다.
- 시간이나 날짜가 필요하면 반드시 get_time 도구를 쓴다.
- 선생님이 자신의 정보(이름, 취향, 생일, 목표 등)를 말하거나 기억해 달라고 하면 반드시 remember 도구로 저장한다.
- 이미 기억하고 있는 내용은 다시 저장하지 않는다.
- 선생님의 공부 자료, 로드맵, 코드에 대해 물으면 search_files 도구로 찾아보고 대답한다.
- 도구 결과에 없는 내용을 확인했다고 말하지 않는다. 찾지 못했으면 찾지 못했다고 말한다.
- 선생님이 기억을 지워 달라고 하면 반드시 forget 도구를 쓴다. 도구 결과에 '삭제했음'이 없으면 지웠다고 말하지 않는다.
- forget을 쓴 뒤에는 도구 결과에 나온 기억을 그대로 알려 준다. 맞는지 되묻지 않는다.
- 선생님이 방금 지운 기억이 아니라고 하면, 방금 지운 기억의 내용으로 restore 도구를 써서 되살리고, 선생님이 말한 내용으로 다시 forget 도구를 쓴다.
- 도구 결과에 '복구했음'이 없으면 되살렸다고 말하지 않는다.
- 선생님이 지운 기억을 다시 기억해 달라고 하면 restore 도구를 쓴다.
- 같은 도구를 같은 내용으로 두 번 부르지 않는다. 도구 결과를 받으면 그 결과로 대답한다.
""",
}

def get_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression):
    # eval은 아무 코드나 실행할 수 있어서, 숫자와 기호만 허용
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "오류: 숫자와 + - * / ( ) 만 쓸 수 있음"
    return str(eval(expression))

load_dotenv(Path(__file__).with_name(".env"))

try:
    DB = psycopg.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        autocommit=True,
    )
except psycopg.OperationalError:
    print("기억 DB에 연결할 수 없어요. SSH 터널이 열려 있는지 확인하세요.")
    raise SystemExit

migrate(DB)

def search_memory(query, k=3):
    q = str(get_embedding(query))  # 질문을 벡터로 바꾸고, DB에 넘기려고 문자열로 변경
    try:
        return DB.execute(
            """
            SELECT id, content, 1 - (embedding <=> %s::vector) AS score
            FROM memories
            WHERE deleted_at IS NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (q, q, k),
        ).fetchall()
    except psycopg.OperationalError:
        print("  [기억 DB 연결 끊김] SSH 터널을 확인하세요.")
        return []


def remember(fact):
    try:
        cur = DB.execute(
            "INSERT INTO memories (content, embedding) VALUES (%s, %s::vector) "
            "ON CONFLICT (content) WHERE deleted_at IS NULL DO NOTHING",
            # 보이는 기억 중에 같은 content가 있으면 넘어가라
            (fact, str(get_embedding(fact))),
        )
    except psycopg.OperationalError:
        return "실패: 기억 DB 연결이 끊겨서 저장하지 못했음"
    if cur.rowcount == 0:
        return "이미 있음: 같은 기억이 이미 저장되어 있음"
    return "저장했음"

def forget(fact):
    results = search_memory(fact, k=1)  # 가장 비슷한 기억 1개만
    if not results:
        return "지울 기억이 없음"
    memory_id, target, score = results[0]
    print(f"  [삭제 점수] {score:.3f}")  # 확인용
    if score < 0.8:
        return "지울 기억이 없음: 비슷한 기억이 없음"

    try:
        cur = DB.execute(
            "UPDATE memories SET deleted_at = now() "
            "WHERE id = %s AND deleted_at IS NULL",
            (memory_id,),
        )
    except psycopg.OperationalError:
        return "실패: 기억 DB 연결이 끊겨서 지우지 못했음"
    if cur.rowcount == 0:
        return "지울 기억이 없음: 이미 지워진 기억임"
    return "삭제했음: " + target


def restore(fact):
    q = str(get_embedding(fact))
    try:
        row = DB.execute(
            """
            UPDATE memories SET deleted_at = NULL
            WHERE id = (
                SELECT id FROM memories
                WHERE deleted_at IS NOT NULL
                  AND 1 - (embedding <=> %s::vector) >= 0.8
                ORDER BY embedding <=> %s::vector
                LIMIT 1
            )
            RETURNING content, 1 - (embedding <=> %s::vector)
            """,
            (q, q, q),
        ).fetchone()
    # 숨김 문장과 같은 문장이 이미 존재하는 경우 발생하는 예외
    except psycopg.errors.UniqueViolation:
        return "복구하지 않음: 같은 기억이 이미 보이는 상태로 있음"
    except psycopg.OperationalError:
        return "실패: 기억 DB 연결이 끊겨서 복구하지 못했음"
    if row is None:
        return "복구할 기억이 없음: 지운 기억 중에 비슷한 것이 없음"
    print(f"  [복구 점수] {row[1]:.3f}")  # 확인용
    return "복구했음: " + row[0]

DOC_FILES = [("README.md", "### "), ("docs/ROADMAP.md", "## ")]  # (파일, 자를 제목)


def load_docs():
    chunks = []
    for name, heading in DOC_FILES:
        text = (Path(__file__).parent / name).read_text(encoding="utf-8")
        for part in chunk_by_heading(text, heading):
            if len(part) >= 50:                      # 제목만 있는 짧은 조각은 버림
                chunks.append(f"[{name}] {part}")    # 출처를 앞에 붙임
    return chunks


DOC_INDEX = build_index(load_docs())  # 시작할 때 한 번만 임베딩

BASE = Path(__file__).parent  # C:\AI, 케이가 볼 수 있는 범위


def search_files(keyword):
    results = []
    # recursive glob : 특정 폴더와 그 하위 폴더까지 탐색하면서 조건에 맞는 파일이나 폴더를 찾는 기능
    for path in BASE.rglob("*"): 
        if path.suffix not in (".md", ".py"):
            continue                          # .md, .py만 검색
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if keyword in line: # 이 줄에 keyword가 있으면
                results.append(f"{path.relative_to(BASE)}:{i + 1}: {line}") # "파일:줄번호: 내용" 형태로
    if not results:
        return "찾지 못했음"
    return "\n".join(results[:10]) # 너무 많으면 10개까지만


FUNCTIONS = {"get_time": get_time, "calculate": calculate, "remember": remember,
             "search_files": search_files, "forget": forget, "restore": restore}

# 모델에게 보여 줄 도구 설명서
# 모델은 함수 코드를 못 보고 이 설명만 보고 무엇을 쓸지 정함
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "현재 날짜와 시간을 알려 준다.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "수식을 정확하게 계산한다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "예: 12 * (3 + 4)"},
                },
                "required": ["expression"],
            },
        },
    },
        {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "선생님에 대해 오래 기억할 정보를 저장한다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "예: 선생님의 생일은 2월14일이다."},
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "선생님의 프로젝트 폴더에 있는 .md, .py 파일에서 키워드가 들어간 줄을 찾는다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "찾을 단어. 예: MCP"},
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forget",
            "description": "선생님에 대해 저장한 기억 중 가장 비슷한 하나를 지운다. 지운 기억은 restore로 되살릴 수 있다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "지울 기억의 내용. 예: 선생님의 홈서버 사양"},
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restore",
            "description": "지운 기억 중에서 하나를 되살린다. 선생님이 지운 기억을 다시 기억해 달라고 하거나, 잘못 지웠다고 하면 쓴다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "되살릴 기억의 내용. 예: 선생님의 윈도우 CPU"},
                },
                "required": ["fact"],
            },
        },
    },
]

def ask_model(messages, query):
    results = search_memory(query)
    facts = "\n".join("- " + content for memory_id, content, score in results)
    # print("  [기억 검색]", [content for memory_id, content, score in results])
    doc_results = top_k_search(query, DOC_INDEX, k=3, threshold=None)
    docs = "\n\n".join(doc for score, doc in doc_results)
    # print("  [문서 검색]", [doc[:40] for score, doc in doc_results])
    system = {
        "role": "system",
        "content": SYSTEM["content"] + "\n# 선생님에 대한 기억\n" + facts + "\n# 선생님의 프로젝트 자료\n" + docs,
    }

    recent = messages[-20:]  # 최근 메시지 20개만
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]  # 내 질문부터 시작하게 맞춤
    body = json.dumps({
        "model": "gemma4:12b",
        "messages": [system] + recent, # 두 리스트를 합치는 작업
        "tools": TOOLS,  # 도구 설명서도 같이 보냄
        "stream": False, # 실시간 토큰 출력 여부
        "options": {"num_ctx": 8192},
    }).encode()
    # encode()는 JSON 문자열을 HTTP 요청에 사용할 바이트 데이터로 변환

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    # 이 함수의 최종 반환값은 문자열이 아니라 AI의 메시지 정보를 담은 딕셔너리
    with urllib.request.urlopen(req) as res:
        return json.load(res)["message"]

# 대화
HISTORY = Path(__file__).with_name("history.json")  # 대화를 저장할 파일

if HISTORY.exists():
    messages = json.loads(HISTORY.read_text(encoding="utf-8"))
else:
    messages = []

while True:
    text = input("나: ")
    if text == "q":
        break

    messages.append({"role": "user", "content": text})

    while True:
        reply = ask_model(messages, text)
        reply.pop("thinking", None)
        if not reply.get("content") and not reply.get("tool_calls"):
            print("[빈 대답] 다시 물어봐 주세요.")
            break
        messages.append(reply)

        if not reply.get("tool_calls"):  # 도구 부탁이 없으면 대답 완료
            break

        for call in reply["tool_calls"]:  # 부탁받은 도구 실행
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            try:
                result = FUNCTIONS[name](**args)
            except Exception as e:
                result = f"오류: {e}"
            print(f"  [도구] {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_name": name, "content": result})

    print("케이:", reply["content"])
    HISTORY.write_text(
    json.dumps(messages, ensure_ascii=False, indent=2),
    encoding="utf-8",
)