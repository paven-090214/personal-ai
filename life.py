import re
import httpx
import ollama
import time
import presence
import llm
import memory
import activity
import documents

from typing import Literal
from pydantic import BaseModel, field_validator
from migrate import migrate
from database import connect
from datetime import timedelta
import timeutil
from pathlib import Path

BASE = Path(__file__).parent
PERSONA = (BASE / "docs" / "persona.md").read_text(encoding="utf-8")
PLACES = ["책상", "책장", "창가", "화이트보드", "소파"]
# 1이면 실제 시간, 600이면 1초가 10분
SPEED = 1
START = timeutil.now()  # 한국 시간대를 붙인 시각


MEMORIES = "선생님과의 기억"  # book에서 이걸 고르면 문서 대신 기억을 돌아봄

# 모델에게 묻다가 날 수 있는 오류: 연결 끊김·시간 초과(httpx), 모델 없음(ollama), 잘못된 답(ValueError), DB·파일(OSError)
ERRORS = (OSError, ValueError, httpx.HTTPError, ollama.ResponseError)

# 무엇을 할지 정할 때(Decision)의 규칙
DECISION_RULES = """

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
- monologue: 소리 내어 하는 말. 선생님이 자리에 있으면 보통은 조용히 지내므로 빈 문자열("")로 두고, 방금 돌아왔거나 꼭 할 말이 있을 때만 선생님에게 한마디 한다. 선생님에게 하는 말은 존댓말을 쓰고, 자신은 "나"가 아니라 "저", "제"라고 한다. 선생님이 없으면 혼잣말을 한다. 혼잣말은 반말로 끝을 흐리며 중얼거린다("~네……", "~는데……"). 케이의 말투로 한두 문장을 쓴다. 최근에 한 말과 비슷한 말은 되풀이하지 않는다.
"""

# 문서나 기억을 읽고 생각을 쓸 때(Review)의 규칙. 행동 결정 필드 설명을 넣지 않음 (넣으면 thought에 섞여 들어옴)
REVIEW_RULES = """

# 지금 상황
- 너는 선생님의 사무실에서 혼자 지내다가, 방금 문서나 선생님에 대한 기억을 읽었다. 지금은 선생님과 대화하는 중이 아니다.

# 답하는 법 (한국어로 쓴다)
- thought: 읽고 든 생각. 케이의 말투로 짧게 한 문장. 존댓말을 쓰고, 자신은 "나"가 아니라 "저", "제"라고 한다. 그리고 선생님 이야기만 하지 말고 내용에 대한 자기 느낌을 쓴다
"""


# 케이가 정한 일의 모양. Literal: 이 중 하나만 고를 수 있음
# 읽을 수 있는 문서는 그때그때 달라서(ingest, 숨김), 결정할 때마다 그 이름들로 만듦
def decision_shape(book_names):
    class Decision(BaseModel):
        action: str
        book: Literal["없음", *book_names, MEMORIES]  # *book_names: 문서 이름(경로)들을 풀어 넣음
        place: Literal[*PLACES]
        minutes: int
        monologue: str
    return Decision


# thought에 섞여 들어온 행동 결정 필드 (예: action": "필기하기")
DECISION_FIELD = re.compile(r'(?<!\w)"?(action|book|place|minutes|monologue)"?\s*:')


# 문서나 기억을 읽은 뒤 채울 답의 모양
class Review(BaseModel):
    thought: str

    # thought가 들어올 때 한 번 검사. 여기서 ValueError를 내면 Pydantic이 ValidationError로 바꿔 줌
    @field_validator("thought")
    @classmethod
    def check_thought(cls, value):
        if not value.strip():
            raise ValueError("생각이 비어 있음")
        if len(set(DECISION_FIELD.findall(value))) >= 2:  # 서로 다른 필드 이름이 2개 이상
            raise ValueError("생각에 행동 결정 데이터가 섞여 있음")
        return value


MODEL = llm.create_chat_model(reasoning=False, num_predict=300)  # 생각 끔, 답은 최대 300토큰


# 모델에게 묻고, shape(Pydantic 클래스) 모양의 답을 딕셔너리로 돌려줌
# rules: 이번 질문에 쓸 규칙 (DECISION_RULES 또는 REVIEW_RULES)
def ask(text, shape, rules):
    result = MODEL.with_structured_output(shape, include_raw=True).invoke([
        {"role": "system", "content": PERSONA + rules},
        {"role": "user", "content": text},
    ])
    # LangChain은 덜 닫힌 JSON도 고쳐 읽어서(parse_partial_json) 잘린 답이 통과함
    # → 모델이 보낸 원래 글을 엄격하게 다시 읽음. 틀리면 ValidationError(ValueError)
    return shape.model_validate_json(result["raw"].content).model_dump()


# 지금 상황을 보여 주고, 케이가 정한 일을 돌려줌. books: {이름(경로): 문서}
def decide(now, place, history, sensei, books):
    recent = "\n".join(activity.describe(a) for a in history[-10:]) or "(아직 없음)"  # 최근 10개만
    decision = ask(
        f"지금 시각: {timeutil.to_text(now)}\n"
        f"지금 있는 곳: {place}\n"
        f"갈 수 있는 곳: {', '.join(PLACES)}\n"
        f"읽을 수 있는 문서: {', '.join(books) or '없음'}\n"
        f"돌아볼 수 있는 선생님과의 기억: {'있음' if memory.available() else '없음'}\n"
        f"선생님: {sensei}\n"
        f"최근에 한 일:\n{recent}\n"
        "이제 무엇을 할지 정해.",
        decision_shape(books),
        DECISION_RULES,
    )

    if decision["book"] == MEMORIES and not memory.available():
        raise ValueError("기억 DB를 쓸 수 없는데 기억을 골랐어요")  # 행동 시작 전에 막음 → 5초 뒤 다시 정함

    decision["minutes"] = max(5, min(decision["minutes"], 480))  # 5분~8시간
    return decision

# 문서를 한 부분만 실제로 읽고, (읽은 부분 번호, 케이의 생각)을 돌려줌. doc: 결정할 때 고른 문서, bookmarks: 책갈피
# 그사이 문서가 바뀌었거나 숨겨졌으면 읽지 않음 → (None, "") (책갈피 그대로)
def read_book(doc, bookmarks):
    revision, page = bookmarks.get(doc["id"], (None, 0))  # page: 마지막으로 읽은 부분 (1부터)
    if revision != doc["revision"]:  # 처음 읽거나, 문서가 바뀌었으면 처음부터
        page = 0
    index = page % doc["parts"]  # 다음에 읽을 조각 번호 (0부터). 끝까지 읽었으면 처음으로
    chunk = documents.read_chunk(doc["id"], doc["revision"], index)
    if chunk is None:
        print("  [읽기 건너뜀] 문서가 바뀌었거나 숨겨졌거나 DB를 읽지 못했어요")
        return None, ""
    place = f"{chunk['location']} " if chunk["location"] else ""  # txt, sql 등은 위치가 없어 부분 번호만 보여 줌
    review = ask(
        "너는 방금 책장에서 문서 한 부분을 읽었다.\n"
        f"문서: {doc['title']} ({doc['path']})\n"
        f"위치: {place}({index + 1}/{doc['parts']} 부분)\n"
        f"--- 읽은 내용 ---\n{chunk['content']}\n--- 끝 ---\n"
        "읽은 내용에서 하나만 골라, 읽고 든 생각을 thought에 케이의 말투로 짧게 한 문장만 써. "
        "내용에 없는 것은 지어내지 마.",
        Review,
        REVIEW_RULES,
    )
    bookmarks[doc["id"]] = (doc["revision"], index + 1)  # 다 읽은 뒤에 넘김
    return index + 1, review["thought"]

# 기억 몇 개를 실제로 꺼내 보고, 꺼낸 기억과 케이의 생각을 돌려줌
def look_back(last):
    memories = memory.random_memories(exclude=last)
    if memories == []:  # 방금 떠올린 것 말고는 없으면, 빼지 않고 다시 뽑음
        memories = memory.random_memories()
    if not memories:  # None(실패) 또는 [](기억이 하나도 없음)
        return None, [], ""
    facts = "\n".join(memory.format_fact(content, created_at) for memory_id, content, created_at in memories)
    review = ask(
        "너는 방금 선생님에 대한 기억을 떠올렸다.\n"
        f"--- 떠올린 기억 ---\n{facts}\n--- 끝 ---\n"
        "모두 선생님의 이야기다. 이 중 하나만 골라, 선생님을 떠올리며 든 생각을 thought에 케이의 말투로 짧게 한 문장만 써. "
        "기억에 없는 것은 지어내지 말고, 기억에 나오지 않은 사람은 꺼내지 마.",
        Review,
        REVIEW_RULES,
    )
    last[:] = [memory_id for memory_id, content, created_at in memories]  # 생각까지 끝난 뒤에 바꿔 둠
    return list(last), [content for memory_id, content, created_at in memories], review["thought"]

# 케이의 시계: 실제로 흐른 시간에 SPEED를 곱함
def clock():
    return START + (timeutil.now() - START) * SPEED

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
        migrate(db)  # 표가 없으면 먼저 만듦 (chat.py와 같음)
        memory.init(db)
        documents.init(db)  # 문서는 빠른 시간 시험에서도 읽음 (기록만 안 남김)
        if SPEED == 1:  # 빠른 시간으로 시험할 때는 기록하지 않음
            activity.init(db)
    # 지난번 기록에서 이어 감. 기록이 없으면(DB 없음, 빠른 시간) 처음부터
    activity.close_unfinished()
    history = activity.recent() or []  # 불러오지 못하면 처음부터 지냄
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
        books = {doc["path"]: doc for doc in documents.readable() or []}  # 결정할 때마다 새로. 실패(None)면 문서 없이
        try:
            decision = decide(clock(), place, history, sensei, books)
        except ERRORS as e:  # 연결 끊김, 시간 초과, 잘못된 답
            print(f"  [결정 실패] {e}")
            time.sleep(5)
            continue
        book = decision["book"]
        doc = books.get(book)  # 문서를 골랐으면 그 문서, 아니면 None ("없음", 기억)
        if doc:  # 문서는 책장에서만 읽음
            decision["place"] = "책장"

        # 1. 시작: 출력하고 "하는 중"으로 기록
        start = clock()  # 생각하는 데 걸린 시간은 빼고, 지금부터 시작
        end = start + timedelta(minutes=decision["minutes"])
        print(f"[{start:%H:%M}~{end:%H:%M}] {place} → {decision['place']}: {decision['action']}  (선생님: {sensei})")
        said = decision["monologue"].strip()
        if said:  # 빈 말이면 조용히 있는 것
            print(f'    "{said}"')
        place = decision["place"]
        activity_id = activity.start(start, place, decision["action"], said, book if doc else None,
                                     doc["id"] if doc else None, doc["revision"] if doc else None)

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
                elif doc:
                    page, thought = read_book(doc, bookmarks)
                    label = f"[읽음] {book} {page}/{doc['parts']}"
            except ERRORS as e:
                print(f"  [생각 실패] {e}")
        if thought:
            print(f"    {label}")
            print(f"    [생각] {thought}")

        # 4. 끝: 끝난 시각과 결과를 기록
        status = "stopped" if stopped else "done"
        activity.finish(activity_id, min(now, end), status, page, memory_ids, thought)
        history.append({
            "started_at": start, "ended_at": min(now, end), "place": place,
            "action": decision["action"], "said": said, "book": book if doc else None,
            "page": page, "thought": thought, "status": status, "facts": facts,
        })
        del history[:-10]  # 최근 10개만 남김 (전부는 DB에 있음)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n케이의 하루를 멈췄어요.")