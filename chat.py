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
21  - forget에서 선생님이 마음을 바꿔 지우지 않기로 한 것이니, 그대로 남겨 뒀다고만 말한다.
""",
}

def get_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression):
    # eval은 아무 코드나 실행할 수 있어서, 숫자와 기호만 허용
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "오류: 숫자와 + - * / ( ) 만 쓸 수 있음"
    return str(eval(expression))

MEMORY = Path(__file__).with_name("memory.json")


def load_memory():
    if MEMORY.exists():
        return json.loads(MEMORY.read_text(encoding="utf-8"))
    return []

MEMORY_INDEX = build_index(load_memory())  # 시작할 때 한 번만 임베딩
def remember(fact):
    facts = load_memory()
    facts.append(fact)
    MEMORY.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    MEMORY_INDEX.append((fact, get_embedding(fact)))  # 새 기억도 바로 검색되게
    return "저장했음"

def forget(fact):
    results = top_k_search(fact, MEMORY_INDEX, k=3, threshold=None)
    if not results:
        return "지울 기억이 없음"

    print("  [승인 필요] 지울 기억의 번호를 고르세요.")
    for i, (score, memory) in enumerate(results):
        print(f"    {i + 1}. {memory}")
    answer = input("  번호 (취소는 n): ")
    
    # isdigit() : 문자열이 숫자로만 이루어졌다면 TRUE 반환
    if not answer.isdigit() or not 1 <= int(answer) <= len(results):
        return "취소됨: 선생님이 지우지 않기로 선택해서 기억을 그대로 남겨 두었음."
    target = results[int(answer) - 1][1]

    facts = load_memory()
    facts.remove(target) # 파이썬 배열에서 삭제
    MEMORY.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8") # 파일에서 삭제

    for i, (memory, vector) in enumerate(MEMORY_INDEX):
        if memory == target:
            del MEMORY_INDEX[i]  # 검색 목록에서도 빼기
            break
    return "삭제했음: " + target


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
             "search_files": search_files, "forget": forget}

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
            "description": "선생님에 대해 저장한 기억 하나를 지운다. 실행 전에 선생님의 승인을 받는다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string", "description": "지울 기억의 내용. 예: 선생님의 홈서버 사양"},
                },
                "required": ["fact"],
            },
        },
    },
]

def ask_model(messages, query):
    results = top_k_search(query, MEMORY_INDEX, k=3, threshold=None)
    facts = "\n".join("- " + fact for score, fact in results)
    print("  [기억 검색]", [fact for score, fact in results])
    doc_results = top_k_search(query, DOC_INDEX, k=3, threshold=None)
    docs = "\n\n".join(doc for score, doc in doc_results)
    print("  [문서 검색]", [doc[:40] for score, doc in doc_results])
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