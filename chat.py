import json
from pathlib import Path

import llm
import timeutil
import activity
import schedule
import docs_search
import memory
import tools
from langchain_core.utils.function_calling import convert_to_openai_tool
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


# 케이가 최근에 한 일 10개를 프롬프트에 넣을 글로 만듦
def recent_activities():
    rows = activity.recent(10)
    if rows is None:
        return "(기록을 불러오지 못함. 최근에 한 일을 모름)"
    if not rows:
        return "(기록 없음)"
    return "\n".join(activity.describe(a) for a in rows)


# 선생님의 다가오는 일정(오늘부터 7일)을 프롬프트에 넣을 글로 만듦
def upcoming_schedules():
    rows = schedule.upcoming(7)
    if rows is None:
        return "(일정을 불러오지 못함. 일정이 있는지 없는지 모름)"
    if not rows:
        return "(오늘부터 7일 동안 저장된 일정 없음)"
    return "\n".join(schedule.describe(s) for s in rows)


# 모델에게 보여 줄 도구 설명서: tools.py의 @tool 함수에서 자동으로 만듦
TOOLS = [convert_to_openai_tool(t) for t in tools.ALL]
FUNCTIONS = {t.name: t for t in tools.ALL}  # 이름 → 도구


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
            + "\n# 지금 시각\n" + timeutil.to_text(timeutil.now())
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
                result = FUNCTIONS[name].invoke(args)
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