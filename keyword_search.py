import math
import re
from collections import Counter
import documents

K1 = 1.2  # 같은 낱말이 여러 번 나올 때 점수를 얼마나 더 줄지
B = 0.75  # 긴 조각의 점수를 얼마나 깎을지 (0이면 안 깎음)
WORD = re.compile(r"[a-z0-9_]+|[가-힣]+")  # 영어·숫자·_ 덩어리 또는 한글 덩어리


# 글을 검색용 낱말로 나눔. 영어는 그대로, 한글은 두 글자씩
# "CHECK 조건에" → ["check", "조건", "건에"]
def split_words(text):
    result = []
    for word in WORD.findall(text.lower()):
        if "가" <= word[0] <= "힣" and len(word) > 1:
            result += [word[i:i + 2] for i in range(len(word) - 1)]
        else:
            result.append(word)
    return result



# 조각들을 미리 세어 둠 (처음에 한 번)
def build_keyword_index(chunks):
    counts = [Counter(split_words(documents.chunk_text(chunk))) for chunk in chunks] # 조각마다 {낱말: 나온 횟수}
    lengths = [sum(count.values()) for count in counts]         # 조각마다 낱말 수
    return {
        "chunks": chunks,
        "counts": counts,
        "lengths": lengths,
        "average": sum(lengths) / len(lengths) if lengths else 0,        # 평균 낱말 수
        "found_in": Counter(word for count in counts for word in count),  # 낱말마다 들어 있는 조각 수
    }


# 낱말이 드물수록 큰 값 (모든 조각에 있는 낱말은 0에 가까움)
def rarity(word, index):
    total, found = len(index["chunks"]), index["found_in"][word]
    return math.log(1 + (total - found + 0.5) / (found + 0.5))


# 질문과 낱말이 겹치는 조각 k개 → [(점수, 조각)], 점수 높은 순 (BM25)
def search_keywords(query, index, k=3):
    words = set(split_words(query))
    results = []
    for chunk, count, length in zip(index["chunks"], index["counts"], index["lengths"]):
        score = 0
        for word in words:
            if word in count:
                long = 1 - B + B * length / index["average"]  # 평균 길이면 1, 길수록 커짐
                score += rarity(word, index) * count[word] * (K1 + 1) / (count[word] + K1 * long)
        if score > 0:
            results.append((score, chunk))
    results.sort(key=lambda result: result[0], reverse=True)
    return results[:k]