import json
from pathlib import Path

import llm
import timeutil
import activity
import schedule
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

# 선생님의 일정
- 날짜가 있고 그날이 지나면 끝나는 일(약속, 예약, 마감, 시험)은 일정이다. 생일, 취향처럼 계속 맞는 사실은 기억(remember)이다.
- 선생님이 일정을 말하면 반드시 add_schedule로 저장한다. 날짜는 '지금 시각'을 보고 지난 날짜가 되지 않게 연도를 정한다.
- 선생님이 일정을 취소해 달라고 하면 반드시 cancel_schedule을 쓴다. 번호는 '선생님의 다가오는 일정'이나 find_schedules 결과의 [번호]에서 고른다.
- 맞는 일정이 여러 개면 어느 것인지 되묻는다. 목록에 없으면 날짜를 묻거나 find_schedules로 찾는다.
- 선생님이 일정이 바뀔 것 같다고만 하면 취소하기 전에 취소할지 먼저 묻는다.
- 도구 결과에 '저장했음'이 없으면 저장했다고, '취소했음'이 없으면 취소했다고 말하지 않는다.
- 일정 결과가 '불러오지 못함'이면 일정이 없다고 말하지 않는다. 지금은 일정을 볼 수 없다고 말한다.
- 일정의 [번호]는 선생님에게 말하지 않는다. 날짜와 할 일로 말한다.
- '다가오는 일정'에 없는 날의 일정을 물으면 find_schedules로 확인한다.
- 선생님이 시각을 정확히 말하지 않으면(점심, 저녁, 오후 등) start_time은 비우고 그 말은 note에 적는다.
- 저장된 일정이 없다고 선생님이 한가한 것은 아니다. 일정 시각이 지났다고 선생님이 그 일을 했다고 단정하지 않는다.

# 내가 한 일
- '내가 최근에 한 일'은 나 자신의 행동 기록이다. 선생님에 대한 기억과 섞지 않는다.
- 내가 한 일을 물으면 기록에 있는 것만 말한다. 기록에 없는 일이나 이유는 지어내지 않는다.
- '내가 최근에 한 일'에 없는 날의 일을 물으면 반드시 recall_activities 도구로 확인한다. 날짜는 '지금 시각'을 보고 2026-12-21처럼 바꿔 쓴다.
- "오늘 하루 뭐 했어?"처럼 하루 전체를 물으면, 그날이 '내가 최근에 한 일'에 있어도 recall_activities로 그날 기록을 모두 확인한다.
- 도구 결과가 '기록 없음'이면 그날 한 일의 기록이 없다고 말하고, '불러오지 못함'이면 지금은 기록을 볼 수 없다고 말한다.
- 기록의 '든 생각'은 그때의 내 생각이다. 선생님에 대한 사실로 말하지 않고, 지금도 맞다고 단정하지 않는다.
- '끝난 기록 없음'인 일은 지금도 하고 있다고 단정하지 않는다.
""",
}

def get_time():
    return timeutil.to_text(timeutil.now())


# 케이가 최근에 한 일 10개를 프롬프트에 넣을 글로 만듦
def recent_activities():
    rows = activity.recent(10)
    if rows is None:
        return "(기록을 불러오지 못함. 최근에 한 일을 모름)"
    if not rows:
        return "(기록 없음)"
    return "\n".join(activity.describe(a) for a in rows)


# 그날 케이가 한 일을 도구 결과 글로 만듦
def recall_activities(date):
    try:
        rows = activity.on_date(date)
    except ValueError:
        return "오류: 날짜는 2026-12-21처럼 써야 함"
    if rows is None:
        return "기록을 불러오지 못함. 그날 한 일을 모름"
    if not rows:
        return f"{date}: 기록 없음"
    text = "\n".join(activity.describe(a) for a in rows)
    total = rows[0]["total"]
    if total > len(rows):
        text = f"(전체 {total}개 중 최근 {len(rows)}개만 보여 줌. 그 앞은 모름)\n" + text
    return text


# 선생님의 다가오는 일정(오늘부터 7일)을 프롬프트에 넣을 글로 만듦
def upcoming_schedules():
    rows = schedule.upcoming(7)
    if rows is None:
        return "(일정을 불러오지 못함. 일정이 있는지 없는지 모름)"
    if not rows:
        return "(오늘부터 7일 동안 저장된 일정 없음)"
    return "\n".join(schedule.describe(s) for s in rows)


# 그날 선생님의 일정을 도구 결과 글로 만듦
def find_schedules(date):
    try:
        rows = schedule.on_date(date)
    except ValueError:
        return "오류: 날짜는 2026-12-21처럼 써야 함"
    if rows is None:
        return "일정을 불러오지 못함. 그날 일정이 있는지 없는지 모름"
    if not rows:
        return f"{date}: 저장된 일정 없음"
    return "\n".join(schedule.describe(s) for s in rows)


def calculate(expression):
    # eval은 아무 코드나 실행할 수 있어서, 숫자와 기호만 허용
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "오류: 숫자와 + - * / ( ) 만 쓸 수 있음"
    return str(eval(expression))

FUNCTIONS = {"get_time": get_time, "calculate": calculate,
             "remember": memory.remember, "forget": memory.forget,
             "restore": memory.restore, "search_files": docs_search.search_files,
             "recall_activities": recall_activities,
             "add_schedule": schedule.add, "cancel_schedule": schedule.cancel,
             "find_schedules": find_schedules}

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
    {
        "type": "function",
        "function": {
            "name": "recall_activities",
            "description": "내(케이)가 그날 한 일의 기록을 찾는다. '내가 최근에 한 일'에 없는 날의 일을 물으면 쓴다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "찾을 날짜. 예: 2026-12-21"},
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_schedule",
            "description": "선생님의 일정(약속, 마감처럼 그날이 지나면 끝나는 일)을 저장한다. 생일처럼 해마다 같은 사실은 remember를 쓴다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "day": {"type": "string", "description": "날짜. 예: 2027-01-05. 올해인지 내년인지는 '지금 시각'을 보고 정한다."},
                    "title": {"type": "string", "description": "할 일을 짧게. 예: 치과"},
                    "start_time": {"type": "string", "description": "시작 시각(24시간). 예: 15:00. 모르면 빈 문자열"},
                    "note": {"type": "string", "description": "덧붙일 말. 없으면 빈 문자열"},
                },
                "required": ["day", "title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_schedule",
            "description": "선생님의 일정 하나를 번호로 취소한다. 번호는 일정 목록에 [번호]로 나온다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "schedule_id": {"type": "integer", "description": "취소할 일정의 번호. 예: 5"},
                },
                "required": ["schedule_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_schedules",
            "description": "그날 선생님의 일정을 찾는다. '선생님의 다가오는 일정'(7일)에 없는 날을 물으면 쓴다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "찾을 날짜. 예: 2027-01-10"},
                },
                "required": ["date"],
            },
        },
    },
]


NUM_CTX = 8192  # 모델이 한 번에 읽을 수 있는 토큰 수


def ask_model(messages, query):
    results = memory.recall(query)
    facts = "\n".join(memory.format_fact(content, created_at) for content, created_at in results)
    # print("  [기억 검색]", [content for content, created_at in results])
    doc_results = docs_search.search_docs(query)
    docs = "\n\n".join(doc for score, doc in doc_results) or "(관련 자료 없음)"
    print("  [문서 검색]", [doc[:40] for score, doc in doc_results])
    
    system = {
        "role": "system",
        "content": SYSTEM["content"]
            + "\n# 지금 시각\n" + get_time()
            + "\n# 내가 최근에 한 일 (기록, 오래된 순)\n" + recent_activities()
            + "\n# 선생님의 다가오는 일정 (오늘부터 7일, [번호]는 취소할 때 씀)\n" + upcoming_schedules()
            + "\n# 선생님에 대한 기억\n" + facts
            + "\n# 선생님의 프로젝트 자료\n" + docs,
    }
    

    recent = messages[-20:]  # 최근 메시지 20개만
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]  # 내 질문부터 시작하게 맞춤
    reply = llm.chat(
        [system] + recent,  # 두 리스트를 합치는 작업
        tools=TOOLS,  # 도구 설명서도 같이 보냄
        options={"num_ctx": NUM_CTX},
        think=True,
    )
    print(f"  [토큰] 읽음 {llm.LAST_USAGE['prompt']}/{NUM_CTX}, 만듦 {llm.LAST_USAGE['answer']}")
    return reply

# 대화
HISTORY = Path(__file__).with_name("history.json")  # 대화를 저장할 파일


def init():
    db = connect()
    if db is None:
        raise SystemExit
    migrate(db)
    memory.init(db)
    activity.init(db)
    schedule.init(db)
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


# 한 번 물을 때 모델에게 묻는 최대 횟수 (도구 5번 + 마지막 대답 1번). 끝없이 도는 것 막기
MAX_ROUNDS = 6


# 말 한마디를 받아 케이의 대답을 돌려줌 (빈 대답이거나 도구를 너무 많이 부르면 None)
def chat(messages, text):
    messages.append({"role": "user", "content": text})

    for _ in range(MAX_ROUNDS):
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
    print(f"  [멈춤] 도구를 {MAX_ROUNDS - 1}번 넘게 불러서 멈췄어요.")
    return None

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
            print("[대답 없음] 다시 물어봐 주세요.")
        else:
            print("케이:", answer)

if __name__ == "__main__":
    main()