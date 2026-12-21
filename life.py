import json
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

PERSONA = (Path(__file__).parent / "docs" / "persona.md").read_text(encoding="utf-8")
PLACES = ["책상", "책장", "창가", "화이트보드", "소파"]
SPEED = 600  # 1이면 실제 시간, 600이면 1초가 10분
START = datetime.now()

RULES = """

# 지금 상황
- 너는 선생님의 사무실에서 혼자 지내고 있다. 지금은 선생님과 대화하는 중이 아니다.
- 지금부터 무엇을 할지 스스로 정한다. 시각과 지금 있는 곳을 보고, 너다운 일을 고른다.
- 이 방 안에서 혼자 할 수 있는 일 하나만 고른다.
- 최근에 한 일을 보고 하루를 자연스럽게 이어 간다. 방금 한 일이나 비슷한 일은 되풀이하지 않는다.

# 답하는 법 (모두 한국어로 쓴다)
- action: 할 일. "창밖 보기"처럼 짧게 쓴다.
- place: 그 일을 할 장소. 다른 곳으로 가서 할 일이면 도착할 곳을 쓴다.
- minutes: 그 일을 할 시간(분). 잠은 몇 시간, 가벼운 일은 몇십 분처럼 실제로 걸릴 만큼 쓴다.
- monologue: 그 일을 시작하며 소리 내어 하는 혼잣말. 케이의 말투로 한두 문장을 쓴다. 혼잣말이어도 존댓말을 쓰고, 자신은 "나"가 아니라 "저", "제"라고 한다.
"""

# 케이가 채울 답의 모양
DECISION = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "place": {"type": "string", "enum": PLACES},  # 이 중 하나만 가능
        "minutes": {"type": "integer"},
        "monologue": {"type": "string"},
    },
    "required": ["action", "place", "minutes", "monologue"],
}


# 지금 상황을 보여 주고, 케이가 정한 일을 딕셔너리로 돌려줌
def decide(now, place, history):
    weekday = "월화수목금토일"[now.weekday()]
    recent = "\n".join(history[-10:]) or "(아직 없음)"  # 최근 10개만
    situation = (
        f"지금 시각: {now:%Y-%m-%d %H:%M} ({weekday}요일)\n"
        f"지금 있는 곳: {place}\n"
        f"갈 수 있는 곳: {', '.join(PLACES)}\n"
        f"최근에 한 일:\n{recent}\n"
        "이제 무엇을 할지 정해."
    )
    body = json.dumps({
        "model": "gemma4:12b",
        "messages": [
            {"role": "system", "content": PERSONA + RULES},
            {"role": "user", "content": situation},
        ],
        "format": DECISION,  # 이 모양으로만 답하게 함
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
        answer = json.load(res)["message"]["content"]
    decision = json.loads(answer)  # 글자로 온 답을 딕셔너리로 바꿈
    decision["minutes"] = max(5, min(decision["minutes"], 480))  # 5분~8시간
    return decision

# 케이의 시계: 실제로 흐른 시간에 SPEED를 곱함
def clock():
    return START + (datetime.now() - START) * SPEED


def main():
    place = "책상"
    history = []
    while True:
        now = clock()
        try:
            decision = decide(now, place, history)
        except (OSError, ValueError) as e:  # 연결 끊김, 시간 초과, 잘못된 답
            print(f"  [결정 실패] {e}")
            time.sleep(5)
            continue

        # timedelta : 두 시각 사이의 시간 간격(기간)을 표현할 때 사용
        end = now + timedelta(minutes=decision["minutes"]) 
        print(f"[{now:%H:%M}~{end:%H:%M}] {place} → {decision['place']}: {decision['action']}")
        print(f'    "{decision["monologue"]}"')

        place = decision["place"]
        history.append(f"- {now:%m-%d %H:%M}~{end:%H:%M} {place}에서 {decision['action']}")
        # 일이 끝날 때까지 기다림
        time.sleep(max(0, (end - clock()).total_seconds() / SPEED))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C로 끄기
        print("\n케이의 하루를 멈췄어요.")