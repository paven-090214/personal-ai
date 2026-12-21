import json
import urllib.request
from datetime import datetime
from pathlib import Path

import docs_search
import memory
from database import connect
from migrate import migrate


SYSTEM = {
    "role": "system",
    "content": (Path(__file__).parent / "docs" / "persona.md").read_text(encoding="utf-8") + """

# 생각하는 법
- 선생님이 무엇을 할지 물으면, 그 일의 목적과 그 목적을 이루는 데 필요한 조건을 먼저 따져 보고 대답한다.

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

FUNCTIONS = {"get_time": get_time, "calculate": calculate,
             "remember": memory.remember, "forget": memory.forget,
            "restore": memory.restore, "search_files": docs_search.search_files}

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

def format_fact(content, created_at):
    if created_at is None:
        return f"- (날짜 모름) {content}"
    return f"- ({created_at.astimezone():%Y-%m-%d %H:%M}) {content}"

def ask_model(messages, query):
    results = memory.search_memory(query, k=10)
    facts = "\n".join(format_fact(content, created_at) for memory_id, content, score, created_at in results)
    # print("  [기억 검색]", [content for memory_id, content, score, created_at in results])
    doc_results = docs_search.search_docs(query)
    docs = "\n\n".join(doc for score, doc in doc_results) or "(관련 자료 없음)"
    print("  [문서 검색]", [doc[:40] for score, doc in doc_results])
    
    system = {
        "role": "system",
        "content": SYSTEM["content"]
            + "\n# 지금 시각\n" + get_time()
            + "\n# 선생님에 대한 기억\n" + facts
            + "\n# 선생님의 프로젝트 자료\n" + docs,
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
        "think": True,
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


def init():
    db = connect()
    migrate(db)
    memory.init(db)
    docs_search.init()

def load_history():
    if HISTORY.exists():
        return json.loads(HISTORY.read_text(encoding="utf-8"))
    return []


def save_history(messages):
    HISTORY.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# 말 한마디를 받아 케이의 대답을 돌려줌 (빈 대답이면 None)
def chat(messages, text):
    messages.append({"role": "user", "content": text})

    while True:
        reply = ask_model(messages, text)
        reply.pop("thinking", None)
        if not reply.get("content") and not reply.get("tool_calls"):
            return None
        messages.append(reply)

        if not reply.get("tool_calls"):  # 도구 부탁이 없으면 대답 완료
            return reply["content"]

        for call in reply["tool_calls"]:  # 부탁받은 도구 실행
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            try:
                result = FUNCTIONS[name](**args)
            except Exception as e:
                result = f"오류: {e}"
            print(f"  [도구] {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_name": name, "content": result})


def main():
    init()
    messages = load_history()
    while True:
        text = input("나: ")
        if text == "q":
            break
        answer = chat(messages, text)
        save_history(messages)
        if answer is None:
            print("[빈 대답] 다시 물어봐 주세요.")
        else:
            print("케이:", answer)


if __name__ == "__main__":
    main()