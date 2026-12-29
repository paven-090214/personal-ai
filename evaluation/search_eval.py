import argparse
import json
import time
from pathlib import Path

import docs_search
import documents
from database import connect
from embedding import embed_query
from keyword_search import search_keywords

ROOT = Path(__file__).parent.parent  # C:\AI (evaluation 한 칸 위)
TEST_FILE = ROOT / "docs" / "search_test.json"
SCORES_FILE = ROOT / "docs" / "search_scores.json"
K = 20  # 20등까지 봄
TOP = 3  # 케이가 실제로 보는 조각 수 (search_docs의 기본 k)

# 줄바꿈과 여러 칸 공백을 한 칸으로 (조각과 근거 글의 줄바꿈이 달라도 비교되게)
def normalize(text):
    return " ".join(text.split())


# 이 조각이 정답인지: 경로가 같고, 근거 글이 들어 있어야 함
def is_answer(chunk, evidence):
    return (chunk["path"] == evidence["path"]
            and normalize(evidence["text"]) in normalize(chunk["content"]))


# 근거마다 몇 등에 나왔는지: [2, None] = 첫 근거는 2등, 둘째 근거는 못 찾음
def find_ranks(results, expected):
    ranks = []
    for evidence in expected:
        rank = None
        for i, (score, chunk) in enumerate(results, start=1):
            if is_answer(chunk, evidence):
                rank = i
                break  # 가장 높은 등수만 필요
        ranks.append(rank)
    return ranks


# 케이와 같은 검색. DB가 실패하면 점수가 틀리게 나오므로 멈춤
def search(query, query_vector):
    results, db_ok = docs_search.search_docs(query, query_vector, k=K)
    if not db_ok:
        raise RuntimeError("책장 DB 검색 실패. SSH 터널을 확인하세요.")
    return results


# 거르기(filter_related)를 끈 검색
def search_without_filter(query, query_vector):
    original = docs_search.filter_related
    docs_search.filter_related = lambda query, merged, vector_results: merged  # 거르지 않고 그대로
    try:
        return search(query, query_vector)
    finally:
        docs_search.filter_related = original  # 중간에 오류가 나도 되돌림


# 질문 하나 채점. keyword_index가 있으면 키워드로만, 없으면 케이와 같은 하이브리드로 찾음
def score_question(question, keyword_index=None):
    start = time.perf_counter()
    if keyword_index is None:
        query_vector = embed_query(question["query"])
        results = search(question["query"], query_vector)
    else:
        results = search_keywords(question["query"], keyword_index, k=K)
    seconds = time.perf_counter() - start  # 아래 raw 검색은 재지 않고, 넓히기는 따로 잼
    # 키워드 검색에는 거르기가 없어서 raw도 같은 결과
    raw_results = search_without_filter(question["query"], query_vector) if keyword_index is None else results

    ranks = find_ranks(results, question["expected"])
    top = results[:TOP]
    start = time.perf_counter()
    wide = docs_search.widen(top)  # 케이에게는 위 3개만 가므로 3개만 넓힘
    wide_seconds = time.perf_counter() - start
    return {
        "id": question["id"],
        "category": question["category"],
        "query": question["query"],
        "need": question["need"],
        "evidence": [e["text"] for e in question["expected"]],
        "ranks": ranks,
        "raw_ranks": find_ranks(raw_results, question["expected"]),
        "best": min((rank for rank in ranks if rank is not None), default=None),
        "count": len(results),  # 거르기를 통과한 조각 수 (답 없는 질문이면 0이어야 함)
        "seconds": seconds,
        "wide_seconds": wide_seconds,
        "wide_ranks": find_ranks(wide, question["expected"]),  # 넓힌 뒤 근거마다 등수
        "chars": len(docs_search.docs_text(top, True)),        # 프롬프트에 들어갈 글자 수
        "wide_chars": len(docs_search.docs_text(wide, True)),
        # 케이가 실제로 보는 위 3개: (점수, 조각, 정답인지)
        "top": [(score, chunk, any(is_answer(chunk, e) for e in question["expected"]))
                for score, chunk in top],
    }


# "Hit@1  10/18 (56%)" 모양으로 출력
def print_ratio(name, count, total):
    print(f"{name}  {count}/{total} ({count / total:.0%})")


# 전체 점수
def print_summary(scores):
    answerable = [s for s in scores if s["need"] != "none"]
    need_all = [s for s in scores if s["need"] == "all"]
    no_answer = [s for s in scores if s["need"] == "none"]

    for k in (1, 3, 10, 20):
        hits = sum(s["best"] is not None and s["best"] <= k for s in answerable)
        print_ratio(f"Hit@{k}", hits, len(answerable))

    # 1등이면 1점, 2등 1/2점, 3등 1/3점 ... 10등 밖이나 못 찾음은 0점
    points = [1 / s["best"] if s["best"] is not None and s["best"] <= 10 else 0
              for s in answerable]
    print(f"MRR@10  {sum(points) / len(points):.3f}")

    found_all = sum(all(rank is not None and rank <= 3 for rank in s["ranks"]) for s in need_all)
    print_ratio("모두 찾음(3등 안)", found_all, len(need_all))

    wrong = sum(s["count"] > 0 for s in no_answer)
    print_ratio("잘못 줌(낮을수록 좋음)", wrong, len(no_answer))

    average = sum(s["seconds"] for s in scores) / len(scores)
    print(f"검색 시간  평균 {average * 1000:.0f}ms")

    if "wide_ranks" in scores[0]:  # 넓히기를 재기 전의 옛 기록에는 없음
        print_wide(answerable, need_all)


# 위 3개에 앞뒤 조각을 붙인 뒤의 점수와 글자 수
def print_wide(answerable, need_all):
    print("\n[위 3개를 넓힌 뒤]")
    found_all = sum(None not in s["wide_ranks"] for s in need_all)
    print_ratio("넓힌 뒤 모두 찾음", found_all, len(need_all))
    print("새로 모두 찾은 질문", [s["id"] for s in need_all
                           if None not in s["wide_ranks"] and not is_pass(s)])
    for name, key in (("넓히기 전", "chars"), ("넓힌 뒤", "wide_chars")):
        chars = [s[key] for s in answerable]
        print(f"글자 수 {name}  평균 {sum(chars) / len(chars):.0f}자, 최대 {max(chars)}자")
    if "wide_seconds" in answerable[0]:  # 시간을 재기 전의 옛 기록에는 없음
        average = sum(s["wide_seconds"] for s in answerable) / len(answerable)
        print(f"넓히는 시간  평균 {average * 1000:.0f}ms")


# 맞은 질문인지: one은 하나라도, all은 모두 3등 안 / none은 조각을 주지 않아야 함
def is_pass(s):
    if s["need"] == "none":
        return s["count"] == 0
    in_top = [rank is not None and rank <= TOP for rank in s["ranks"]]
    return all(in_top) if s["need"] == "all" else any(in_top)


# 종류별로 맞은 질문 수
def print_categories(scores):
    print("\n[종류별 맞음]")
    for category in dict.fromkeys(s["category"] for s in scores):  # 중복을 빼고 나온 순서대로
        group = [s for s in scores if s["category"] == category]
        print_ratio(category, sum(is_pass(s) for s in group), len(group))


# 근거 하나가 왜 3등 안에 없는지
def fail_reason(rank, raw_rank):
    if rank is not None:
        return f"순서가 밀림 ({rank}등)"
    if raw_rank is not None:
        return f"기준에 걸림 (기준 없으면 {raw_rank}등)"
    return f"못 찾음 ({K}등 밖)"


# 틀린 질문마다 이유와, 위 3개에 나온 조각
def print_failures(scores):
    print("\n[틀린 질문]")
    for s in scores:
        if is_pass(s):
            continue
        print(f"\n{s['id']}번 ({s['category']}) {s['query']}")

        missing = [(rank, raw_rank, text)
                   for rank, raw_rank, text in zip(s["ranks"], s["raw_ranks"], s["evidence"])
                   if rank is None or rank > TOP]
        if s["need"] == "none":
            print("  이유: 답이 없는데 조각을 줌")
        elif s["need"] == "one":  # 하나만 찾으면 되므로 가장 가까웠던 근거만
            missing = [min(missing, key=lambda m: m[1] or K + 1)]
        for rank, raw_rank, text in missing:
            print(f"  이유: {fail_reason(rank, raw_rank)} - {text}")

        for score, chunk, correct in s["top"]:
            mark = "O" if correct else "X"
            print(f"  {mark} {score:.3f} {normalize(documents.chunk_text(chunk))[:80]}")


# 저장된 기록: {이름: 질문별 점수}. 아직 파일이 없으면 {}
def load_records():
    if not SCORES_FILE.exists():
        return {}
    return json.loads(SCORES_FILE.read_text(encoding="utf-8"))


# 같은 이름이 있으면 새 점수로 바꾸고, 가장 최근 기록이 되게 맨 뒤로 보냄
def save_record(records, name, scores):
    records.pop(name, None)
    records[name] = [{key: s[key] for key in ("id", "need", "ranks", "best", "count", "seconds",
                                             "wide_ranks", "chars", "wide_chars", "wide_seconds")}
                     for s in scores]
    SCORES_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n'{name}' 이름으로 저장함")


# 질문 하나의 결과를 비교할 값으로: (맞음, 세부 점수). 클수록 좋음
def quality(s):
    if s["need"] == "none":
        return is_pass(s), -s["count"]  # 잘못 준 조각이 적을수록 좋음
    ranks = s["ranks"] if s["need"] == "all" else [s["best"]]
    return is_pass(s), sum(1 / rank for rank in ranks if rank is not None)


# 비교할 때 보여 줄 짧은 글: "맞음 [2, 1]", "틀림 조각 3개"
def result_text(s):
    detail = f"조각 {s['count']}개" if s["need"] == "none" else s["ranks"]
    return f"{'맞음' if is_pass(s) else '틀림'} {detail}"


# 가장 최근 기록과 비교해 좋아진·나빠진 질문
def print_changes(records, scores):
    if not records:
        print("\n[비교] 지난 기록이 없음")
        return
    name, old_scores = list(records.items())[-1]
    print(f"\n[지난 기록: {name}]")
    print_summary(old_scores)

    old_by_id = {s["id"]: s for s in old_scores}
    pairs = [(old_by_id[s["id"]], s) for s in scores if s["id"] in old_by_id]
    better = [(old, new) for old, new in pairs if is_pass(new) and not is_pass(old)]
    worse = [(old, new) for old, new in pairs if is_pass(old) and not is_pass(new)]
    for title, changes in (("좋아진 질문", better), ("나빠진 질문", worse)):
        print(f"\n[{title}] {len(changes)}개")
        for old, new in changes:
            print(f"  {new['id']}번 {result_text(old)} → {result_text(new)}  {new['query']}")

    same = [(old, new) for old, new in pairs if is_pass(old) == is_pass(new)]
    up = [new["id"] for old, new in same if quality(new) > quality(old)]
    down = [new["id"] for old, new in same if quality(new) < quality(old)]
    print(f"\n[맞고 틀림은 그대로, 순위나 조각 수만 바뀜] 좋아짐 {up} / 나빠짐 {down}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="남겨 둔 질문만 채점 (b-7에서만)")
    parser.add_argument("--save", metavar="이름", help="이 이름으로 점수 저장 (예: vector)")
    parser.add_argument("--keyword", action="store_true", help="키워드 검색만 채점")
    args = parser.parse_args()
    if args.holdout and args.save:
        parser.error("--holdout 점수는 저장하지 않아요.")

    db = connect()
    if db is None:
        return
    # 이 연결에서만 documents라는 이름이 library 문서만 가리킴 (진짜 표는 그대로, 연결이 끝나면 사라짐)
    # 기기에서 넣은 문서가 섞이면 옛 점수와 견줄 수 없어서
    db.execute("CREATE TEMP VIEW documents AS SELECT * FROM public.documents WHERE source = 'library'")
    documents.init(db)
    docs_search.init()

    questions = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    questions = [q for q in questions if q["holdout"] == args.holdout]
    keyword_index = docs_search.KEYWORD_INDEX if args.keyword else None
    scores = [score_question(q, keyword_index) for q in questions]
    print_summary(scores)
    print_categories(scores)
    print_failures(scores)
    if args.holdout:
        return  # 지난 기록은 튜닝용 질문이라 비교할 수 없음
    records = load_records()
    print_changes(records, scores)
    if args.save:
        save_record(records, args.save, scores)


if __name__ == "__main__":
    main()