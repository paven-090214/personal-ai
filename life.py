import json
import time
import presence
import urllib.request
import memory
import activity

from database import connect
from datetime import datetime, timedelta
from pathlib import Path
from chunking import chunk_by_heading

BASE = Path(__file__).parent
PERSONA = (BASE / "docs" / "persona.md").read_text(encoding="utf-8")
PLACES = ["책상", "책장", "창가", "화이트보드", "소파"]
SPEED = 1  # 1이면 실제 시간, 600이면 1초가 10분
START = datetime.now().astimezone()  # 한국 시간대를 붙인 시각

# 케이가 읽을 수 있는 문서: 제목 -> (파일, 자를 제목)
BOOKS = {
    "프로젝트 소개": ("README.md", "### "),
    "선생님의 학습 계획": ("docs/ROADMAP.md", "## "),
    "달빛 우체국 기획서": ("docs/game_plan.md", "## "),
}

MEMORIES = "선생님과의 기억"  # book에서 이걸 고르면 문서 대신 기억을 돌아봄

RULES = """

# 지금 상황
- 너는 선생님의 사무실에서 지내고 있다. 지금은 선생님과 대화하는 중이 아니다.
- 지금부터 무엇을 할지 스스로 정한다. 시각과 지금 있는 곳을 보고, 너다운 일을 고른다.
- 이 방 안에서 혼자 할 수 있는 일 하나만 고른다.
- 최근에 한 일을 보고 하루를 자연스럽게 이어 간다. 방금 한 일이나 비슷한 일은 되풀이하지 않는다.
- 선생님이 자리에 있으면 방해하지 않게 지내고, 선생님을 기다린다고 말하지 않는다. 자리에 없으면 선생님에게 말을 걸지 않는다.
- 선생님이 방금 돌아왔으면 먼저 짧게 맞이한다.
- 읽을 수 있는 것은 "읽을 수 있는 문서"에 있는 것뿐이다. 다른 책이나 서류를 읽거나 정리한다고 하지 않는다.

# 답하는 법 (모두 한국어로 쓴다)
- action: 할 일. "창밖 보기"처럼 짧게 쓴다.
- book: 문서를 읽기로 했으면 그 문서의 제목, 기억을 돌아보기로 했으면 "선생님과의 기억", 둘 다 아니면 "없음". 문서는 책장에서 읽는다.
- place: 그 일을 할 장소. 다른 곳으로 가서 할 일이면 도착할 곳을 쓴다.
- minutes: 그 일을 할 시간(분). 잠은 몇 시간, 가벼운 일은 몇십 분처럼 실제로 걸릴 만큼 쓴다.
- monologue: 소리 내어 하는 말. 선생님이 자리에 있으면 보통은 조용히 지내므로 빈 문자열("")로 두고, 방금 돌아왔거나 꼭 할 말이 있을 때만 선생님에게 한마디 한다. 선생님이 없으면 혼잣말을 한다. 케이의 말투로 한두 문장을 쓴다. 존댓말을 쓰고, 자신은 "나"가 아니라 "저", "제"라고 한다. 최근에 한 말과 비슷한 말은 되풀이하지 않는다.
"""

# 지금 상황을 보여 주고, 케이가 정한 일을 딕셔너리로 돌려줌
# 케이가 채울 답의 모양
DECISION = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "book": {"type": "string", "enum": ["없음", *BOOKS]},  # *BOOKS: 제목들을 풀어 넣음
        "place": {"type": "string", "enum": PLACES},  # 이 중 하나만 가능
        "minutes": {"type": "integer"},
        "monologue": {"type": "string"},
    },
    "required": ["action", "book", "place", "minutes", "monologue"],
}


# 문서를 읽은 뒤 채울 답의 모양
REVIEW = {
    "type": "object",
    "properties": {"thought": {"type": "string"}},
    "required": ["thought"],
}


# 모델에게 묻고, 정해진 모양(shape)의 답을 딕셔너리로 돌려줌
def ask(text, shape):
    body = json.dumps({
        "model": "gemma4:12b",
        "messages": [
            {"role": "system", "content": PERSONA + RULES},
            {"role": "user", "content": text},
        ],
        "format": shape,  # 이 모양으로만 답하게 함
        "stream": False,
        "options": {"num_ctx": 8192, "num_predict": 300},  # 답은 최대 300토큰
        "think": False,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as res:
        return json.loads(json.load(res)["message"]["content"])


# 짧은 조각(제목뿐인 부분)은 다음 조각 앞에 붙임
def merge_short(parts, min_len=60):
    merged = []
    carry = ""  # 아직 붙이지 못하고 들고 있는 짧은 조각
    for part in parts:
        part = carry + part
        if len(part) < min_len:  # 아직 짧으면 들고 다음으로
            carry = part + "\n\n"
        else:
            merged.append(part)
            carry = ""
    if carry:  # 마지막 조각이 짧으면 그대로 넣음
        merged.append(carry.strip())
    return merged


# 행동 기록 하나를 케이에게 보여 줄 한 줄로 바꿈
def describe(a):
    start = a["started_at"].astimezone()  # DB의 세계 표준시를 한국 시간으로
    end = f"{a['ended_at'].astimezone():%H:%M}" if a["ended_at"] else "?"
    text = f"- {start:%m-%d %H:%M}~{end} {a['place']}에서 {a['action']}"
    if a["status"] == "stopped":
        text += " (하다가 멈춤)"
    if a["said"]:
        text += f' / 한 말: "{a["said"]}"'
    if a["thought"]:
        if a["page"]:
            text += f" / [읽음] {a['book']} {a['page']}부분"
        elif a["facts"]:
            text += f" / [기억] {' / '.join(a['facts'])}"
        text += f" / 든 생각: {a['thought']}"
    return text


# 지금 상황을 보여 주고, 케이가 정한 일을 돌려줌
def decide(now, place, history, sensei):
    weekday = "월화수목금토일"[now.weekday()]
    recent = "\n".join(describe(a) for a in history[-10:]) or "(아직 없음)"  # 최근 10개만
    decision = ask(
        f"지금 시각: {now:%Y-%m-%d %H:%M} ({weekday}요일)\n"
        f"지금 있는 곳: {place}\n"
        f"갈 수 있는 곳: {', '.join(PLACES)}\n"
        f"읽을 수 있는 문서: {', '.join(BOOKS)}\n"
        f"돌아볼 수 있는 선생님과의 기억: {'없음' if memory.DB is None else '있음'}\n"
        f"선생님: {sensei}\n"
        f"최근에 한 일:\n{recent}\n"
        "이제 무엇을 할지 정해.",
        DECISION,
    )
    decision["minutes"] = max(5, min(decision["minutes"], 480))  # 5분~8시간
    return decision

# 문서를 한 부분만 실제로 읽고, 케이의 생각을 돌려줌. bookmarks는 책갈피
def read_book(book, bookmarks):
    file, heading = BOOKS[book]
    parts = merge_short(chunk_by_heading((BASE / file).read_text(encoding="utf-8"), heading))
    page = bookmarks.get(book, 0) % len(parts)  # 끝까지 읽었으면 처음부터
    review = ask(
        f"너는 방금 '{book}'의 {page + 1}/{len(parts)} 부분을 읽었다.\n"
        f"--- 읽은 내용 ---\n{parts[page]}\n--- 끝 ---\n"
        "읽은 내용에서 하나만 골라, 읽고 든 생각을 thought에 케이의 말투로 짧게 한 문장만 써. "
        "내용에 없는 것은 지어내지 마.",
        REVIEW,
    )
    bookmarks[book] = page + 1  # 다 읽은 뒤에 넘김
    return page + 1, len(parts), review["thought"]

# 기억 몇 개를 실제로 꺼내 보고, 꺼낸 기억과 케이의 생각을 돌려줌
def look_back(last):
    # 방금 떠올린 기억은 빼고 뽑고, 남은 게 없으면 빼지 않고 다시 뽑음
    memories = memory.random_memories(exclude=last) or memory.random_memories()
    last[:] = [memory_id for memory_id, content, created_at in memories]  # 이번에 떠올린 기억 번호로 바꿔 둠
    if not memories:  # 기억이 없거나 연결이 끊김
        return None, [], ""
    facts = "\n".join(memory.format_fact(content, created_at) for memory_id, content, created_at in memories)
    review = ask(
        "너는 방금 선생님에 대한 기억을 떠올렸다.\n"
        f"--- 떠올린 기억 ---\n{facts}\n--- 끝 ---\n"
        "모두 선생님의 이야기다. 이 중 하나만 골라, 선생님을 떠올리며 든 생각을 thought에 케이의 말투로 짧게 한 문장만 써. "
        "기억에 없는 것은 지어내지 말고, 기억에 나오지 않은 사람은 꺼내지 마.",
        REVIEW,
    )
    return list(last), [content for memory_id, content, created_at in memories], review["thought"]

# 케이의 시계: 실제로 흐른 시간에 SPEED를 곱함
def clock():
    return START + (datetime.now().astimezone() - START) * SPEED

# 일이 끝나거나 선생님이 돌아올 때까지 기다림. 마지막으로 본 자리 비움 여부를 돌려줌
def wait_until(end, was_away):
    while clock() < end:
        away = presence.is_away()
        if was_away and not away:  # 돌아오셨으면 하던 일을 멈춤
            break
        was_away = away
        time.sleep(min(1, max(0, (end - clock()).total_seconds() / SPEED)))
    return was_away


def main():
    db = connect()
    if db is not None:  # 연결이 없으면 기억 없이 지냄
        memory.init(db)
        DECISION["properties"]["book"]["enum"].append(MEMORIES)
        if SPEED == 1:  # 빠른 시간으로 시험할 때는 기록하지 않음
            activity.init(db)
    # 지난번 기록에서 이어 감. 기록이 없으면(DB 없음, 빠른 시간) 처음부터
    activity.close_unfinished()
    history = activity.recent()
    bookmarks = activity.bookmarks()  # 문서마다 어디까지 읽었는지
    last_memories = activity.last_memory_ids()  # 직전에 떠올린 기억
    place = history[-1]["place"] if history else "책상"
    if history:
        print(f"[이어 감] 최근 기록 {len(history)}개, 지금 있는 곳: {place}, 책갈피: {bookmarks}")
    was_away = presence.is_away()
    while True:
        away = presence.is_away()  # 한 번만 확인하고 같이 씀
        returned = was_away and not away
        was_away = away
        sensei = presence.describe(returned, away)
        try:
            decision = decide(clock(), place, history, sensei)
        except (OSError, ValueError) as e:  # 연결 끊김, 시간 초과, 잘못된 답
            print(f"  [결정 실패] {e}")
            if hasattr(e, "read"):  # Ollama가 보낸 자세한 이유
                print(f"    {e.read().decode()}")
            time.sleep(5)
            continue
        book = decision["book"]
        if book in BOOKS:  # 문서는 책장에서만 읽음
            decision["place"] = "책장"

        # 1. 시작: 출력하고 "하는 중"으로 기록
        start = clock()  # 생각하는 데 걸린 시간은 빼고, 지금부터 시작
        end = start + timedelta(minutes=decision["minutes"])
        print(f"[{start:%H:%M}~{end:%H:%M}] {place} → {decision['place']}: {decision['action']}  (선생님: {sensei})")
        said = decision["monologue"].strip()
        if said:  # 빈 말이면 조용히 있는 것
            print(f'    "{said}"')
        place = decision["place"]
        activity_id = activity.start(start, place, decision["action"], said, book if book in BOOKS else None)

        # 2. 하는 동안 기다림
        was_away = wait_until(end, was_away)
        now = clock()
        stopped = now < end

        # 3. 다 했으면 그때 읽거나 떠올리고 생각함. 멈췄으면 하지 않음 (책갈피도 그대로)
        page, memory_ids, facts, thought = None, None, [], ""
        if not stopped:
            try:
                if book == MEMORIES:
                    memory_ids, facts, thought = look_back(last_memories)
                    label = f"[기억] {' / '.join(facts)}"
                elif book != "없음":
                    page, total, thought = read_book(book, bookmarks)
                    label = f"[읽음] {book} {page}/{total}"
            except (OSError, ValueError) as e:
                print(f"  [생각 실패] {e}")
        if thought:
            print(f"    {label}")
            print(f"    [생각] {thought}")

        # 4. 끝: 끝난 시각과 결과를 기록
        status = "stopped" if stopped else "done"
        activity.finish(activity_id, min(now, end), status, page, memory_ids, thought)
        history.append({
            "started_at": start, "ended_at": min(now, end), "place": place,
            "action": decision["action"], "said": said, "book": book if book in BOOKS else None,
            "page": page, "thought": thought, "status": status, "facts": facts,
        })


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n케이의 하루를 멈췄어요.")