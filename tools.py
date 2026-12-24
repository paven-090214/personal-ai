from typing import Annotated

from langchain_core.tools import tool

import activity
import docs_search
import memory
import schedule
import timeutil
from embedding import embed_query

# 케이가 대화에서 쓸 수 있는 도구 모음
# @tool: 함수 설명(""" """)과 인자 설명(Annotated)을 읽어 모델에게 보여 줄 설명서를 자동으로 만듦
# 모델은 함수 코드를 못 보고 이 설명만 보고 무엇을 쓸지 정함
# memory, schedule 등은 LangChain을 모르게 두고, 여기서 감싸기만 함


@tool
def get_time() -> str:
    """현재 날짜와 시간을 알려 준다."""
    return timeutil.to_text(timeutil.now())


@tool
def calculate(expression: Annotated[str, "예: 12 * (3 + 4)"]) -> str:
    """수식을 정확하게 계산한다."""
    # eval은 아무 코드나 실행할 수 있어서, 숫자와 기호만 허용
    if not set(expression) <= set("0123456789+-*/(). ") or "**" in expression:
        return "오류: 숫자와 + - * / ( ) 만 쓸 수 있음"
    return str(eval(expression))


@tool
def remember(fact: Annotated[str, "예: 선생님의 생일은 2월14일이다."]) -> str:
    """선생님에 대해 오래 기억할 정보를 저장한다."""
    return memory.remember(fact)


@tool
def search_documents(query: Annotated[str, "찾을 내용을 짧은 말로. 예: 달빛 우체국 등장인물"]) -> str:
    """선생님의 문서(로드맵, 기획서 같은 책장 자료)에서 뜻이 비슷한 부분을 찾는다. '선생님의 프로젝트 자료'에 이미 답이 있으면 쓰지 않는다. 답이 없을 때만 질문과 다른 말로 바꿔서 쓴다."""
    results, db_ok = docs_search.search_docs(query, embed_query(query))
    return docs_search.docs_text(docs_search.widen(results), db_ok)


@tool
def search_files(keyword: Annotated[str, "찾을 단어. 예: MCP"]) -> str:
    """선생님의 프로젝트 폴더에 있는 .md, .py 파일에서 키워드가 들어간 줄을 찾는다."""
    return docs_search.search_files(keyword)


@tool
def forget(fact: Annotated[str, "지울 기억의 내용. 예: 선생님의 홈서버 사양"]) -> str:
    """선생님에 대해 저장한 기억 중 가장 비슷한 하나를 지운다. 지운 기억은 restore로 되살릴 수 있다."""
    return memory.forget(fact)


@tool
def restore(fact: Annotated[str, "되살릴 기억의 내용. 예: 선생님의 윈도우 CPU"]) -> str:
    """지운 기억 중에서 하나를 되살린다. 선생님이 지운 기억을 다시 기억해 달라고 하거나, 잘못 지웠다고 하면 쓴다."""
    return memory.restore(fact)


@tool
def recall_activities(date: Annotated[str, "찾을 날짜. 예: 2026-12-21"]) -> str:
    """내(케이)가 그날 한 일의 기록을 찾는다. '내가 최근에 한 일'에 없는 날의 일을 물으면 쓴다."""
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


@tool
def add_schedule(
    day: Annotated[str, "날짜. 예: 2027-01-05. 올해인지 내년인지는 '지금 시각'을 보고 정한다."],
    title: Annotated[str, "할 일을 짧게. 예: 치과"],
    start_time: Annotated[str, "시작 시각(24시간). 예: 15:00. 모르면 빈 문자열"] = "",
    note: Annotated[str, "덧붙일 말. 없으면 빈 문자열"] = "",
) -> str:
    """선생님의 일정(약속, 마감처럼 그날이 지나면 끝나는 일)을 저장한다. 생일처럼 해마다 같은 사실은 remember를 쓴다."""
    return schedule.add(day, title, start_time, note)


@tool
def cancel_schedule(schedule_id: Annotated[int, "취소할 일정의 번호. 예: 5"]) -> str:
    """선생님의 일정 하나를 번호로 취소한다. 번호는 일정 목록에 [번호]로 나온다."""
    return schedule.cancel(schedule_id)


MAX_SCHEDULE_DAYS = 31  # find_schedules로 한 번에 찾을 수 있는 최대 날 수 (결과가 너무 길어지지 않게)


@tool
def find_schedules(
    start_date: Annotated[str, "찾기 시작할 날짜. 예: 2026-12-28"],
    end_date: Annotated[str, "마지막 날짜(이 날도 포함). 하루만 찾으면 비워 둔다. 예: 2027-01-03"] = "",
) -> str:
    """기간 안의 선생님 일정을 한 번에 찾는다. '다음 주'처럼 여러 날을 물으면 하루씩 나눠 부르지 말고 시작일과 끝일로 한 번에 찾는다. '선생님의 다가오는 일정'(7일)에 없는 날을 물으면 쓴다."""
    try:
        start, _ = schedule.parse(start_date)
        end, _ = schedule.parse(end_date) if end_date else (start, None)
    except ValueError:
        return "오류: 날짜는 2026-12-21처럼 써야 함"
    if end < start:
        return "오류: 끝 날짜가 시작 날짜보다 앞임"
    if (end - start).days + 1 > MAX_SCHEDULE_DAYS:
        return f"오류: 한 번에 {MAX_SCHEDULE_DAYS}일까지만 찾을 수 있음. 기간을 나눠서 찾아야 함"

    rows = schedule.between(start, end)
    if rows is None:
        return "일정을 불러오지 못함. 그 기간에 일정이 있는지 없는지 모름"
    period = f"{start}" if start == end else f"{start} ~ {end}"
    if not rows:
        return f"{period}: 저장된 일정 없음"
    return "\n".join(schedule.describe(s) for s in rows)


# 모델에게 줄 도구 목록 (예전 TOOLS와 같은 순서)
ALL = [get_time, calculate, remember, search_documents, search_files, forget, restore,
       recall_activities, add_schedule, cancel_schedule, find_schedules]