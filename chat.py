import json
import urllib.request
from datetime import datetime
from pathlib import Path

SYSTEM = {
    "role": "system",
    "content": (Path(__file__).parent / "docs" / "persona.md").read_text(encoding="utf-8") + """
# 도구
- 계산은 아무리 쉬워도 직접 하지 말고 반드시 calculate 도구를 쓴다.
- 시간이나 날짜가 필요하면 반드시 get_time 도구를 쓴다.
""",
}

def get_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression):
    # eval은 아무 코드나 실행할 수 있어서, 숫자와 기호만 허용
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "오류: 숫자와 + - * / ( ) 만 쓸 수 있음"
    return str(eval(expression))


FUNCTIONS = {"get_time": get_time, "calculate": calculate}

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
]

def ask_model(messages):
    body = json.dumps({
        "model": "gemma4:12b",
        "messages": [SYSTEM] + messages,
        "tools": TOOLS,  # 도구 설명서도 같이 보냄
        "stream": False,
        "options": {"num_ctx": 8192},
    }).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req) as res:
        return json.load(res)["message"]

# 대화
messages = []

while True:
    text = input("나: ")
    if text == "q":
        break

    messages.append({"role": "user", "content": text})

    while True:
        reply = ask_model(messages)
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