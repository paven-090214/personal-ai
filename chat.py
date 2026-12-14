import json
import urllib.request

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


FUNCTIONS = {"get_time": get_time, "calculate": calculate, "remember": remember}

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
]

def ask_model(messages, query):
    results = top_k_search(query, MEMORY_INDEX, k=3, threshold=None)
    facts = "\n".join("- " + fact for score, fact in results)
    print("  [기억 검색]", [fact for score, fact in results])
    system = {
        "role": "system",
        "content": SYSTEM["content"] + "\n# 선생님에 대한 기억\n" + facts,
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