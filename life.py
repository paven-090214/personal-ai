import json
import time
import presence
import urllib.request

from datetime import datetime, timedelta
from pathlib import Path
from chunking import chunk_by_heading

BASE = Path(__file__).parent
PERSONA = (BASE / "docs" / "persona.md").read_text(encoding="utf-8")
PLACES = ["책상", "책장", "창가", "화이트보드", "소파"]
SPEED = 600  # 1이면 실제 시간, 600이면 1초가 10분
START = datetime.now()

# 케이가 읽을 수 있는 문서: 제목 -> (파일, 자를 제목)
BOOKS = {
    "프로젝트 소개": ("README.md", "### "),
    "선생님의 학습 계획": ("docs/ROADMAP.md", "## "),
    "달빛 우체국 기획서": ("docs/game_plan.md", "## "),
}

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
- book: 문서를 읽기로 했으면 그 문서의 제목, 읽지 않으면 "없음".
- place: 그 일을 할 장소. 다른 곳으로 가서 할 일이면 도착할 곳을 쓴다.
- minutes: 그 일을 할 시간(분). 잠은 몇 시간, 가벼운 일은 몇십 분처럼 실제로 걸릴 만큼 쓴다.
- monologue: 그 일을 시작하며 소리 내어 하는 말. 선생님이 있으면 선생님에게 하는 짧은 한마디, 없으면 혼잣말이다. 케이의 말투로 한두 문장을 쓴다. 어느 쪽이든 존댓말을 쓰고, 자신은 "나"가 아니라 "저", "제"라고 한다.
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
        "options": {"num_ctx": 8192},
        "think": False,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as res:
        return json.loads(json.load(res)["message"]["content"])


# 지금 상황을 보여 주고, 케이가 정한 일을 돌려줌
def decide(now, place, history, sensei):
    weekday = "월화수목금토일"[now.weekday()]
    recent = "\n".join(history[-10:]) or "(아직 없음)"  # 최근 10개만
    decision = ask(
        f"지금 시각: {now:%Y-%m-%d %H:%M} ({weekday}요일)\n"
        f"지금 있는 곳: {place}\n"
        f"갈 수 있는 곳: {', '.join(PLACES)}\n"
        f"읽을 수 있는 문서: {', '.join(BOOKS)}\n"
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
    parts = chunk_by_heading((BASE / file).read_text(encoding="utf-8"), heading)
    page = bookmarks.get(book, 0) % len(parts)  # 끝까지 읽었으면 처음부터
    bookmarks[book] = page + 1
    review = ask(
        f"너는 방금 '{book}'의 {page + 1}/{len(parts)} 부분을 읽었다.\n"
        f"--- 읽은 내용 ---\n{parts[page]}\n--- 끝 ---\n"
        "thought에 읽고 든 생각을 케이의 말투로 한두 문장 써. "
        "읽은 내용에 나온 것을 구체적으로 하나 짚고, 내용에 없는 것은 지어내지 마.",
        REVIEW,
    )
    return f"{page + 1}/{len(parts)}", review["thought"]

# 케이의 시계: 실제로 흐른 시간에 SPEED를 곱함
def clock():
    return START + (datetime.now() - START) * SPEED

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
    place = "책상"
    history = []
    bookmarks = {}  # 문서마다 어디까지 읽었는지
    was_away = presence.is_away()
    while True:
        returned = was_away and not presence.is_away()
        was_away = presence.is_away()
        sensei = presence.describe(returned)
        try:
            decision = decide(clock(), place, history, sensei)
            book = decision["book"]
            if book != "없음":
                page, thought = read_book(book, bookmarks)
        except (OSError, ValueError) as e:  # 연결 끊김, 시간 초과, 잘못된 답
            print(f"  [결정 실패] {e}")
            time.sleep(5)
            continue

        start = clock()  # 생각하는 데 걸린 시간은 빼고, 지금부터 시작
        end = start + timedelta(minutes=decision["minutes"])
        print(f"[{start:%H:%M}~{end:%H:%M}] {place} → {decision['place']}: {decision['action']}  (선생님: {sensei})")
        print(f'    "{decision["monologue"]}"')
        note = ""
        if book != "없음":
            print(f"    [읽음] {book} {page}: {thought}")
            note = f" / '{book}' {page} 읽고 든 생각: {thought}"

        place = decision["place"]
        was_away = wait_until(end, was_away)
        now = clock()
        stopped = " (하다가 멈춤)" if now < end else ""
        history.append(f"- {start:%m-%d %H:%M}~{min(now, end):%H:%M} {place}에서 {decision['action']}{stopped}{note}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n케이의 하루를 멈췄어요.")