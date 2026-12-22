import re

def chunk_by_heading(text, heading="### "): # 마크다운 제목 ### 뒤에 반드시 한 칸을 띄움
    chunks = []
    for part in text.split("\n" + heading):  # "### "가 나올 때마다 자르기
        part = part.strip()          # 앞뒤 빈 줄 없애기
        if part:                     # 빈 조각은 버리기
            chunks.append(part)
    return chunks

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


# 길게 쪼갤 때 자를 곳: 큰 단위부터 (자르는 규칙, 다시 이을 때 넣을 글자)
SPLITTERS = [
    (r"\n\s*\n", "\n\n"),         # 문단 (빈 줄)
    (r"\n", "\n"),                # 줄 (목록 한 줄 한 줄)
    (r"(?<=[.!?])\s+", " "),      # 문장 (. ! ? 뒤의 띄어쓰기)
]


# [(위치, 글), ...]을 받아 size 글자 이하의 [(위치, 조각), ...]으로 자름
# 위치가 다른 부분끼리는 합치지 않음 (출처가 섞이지 않게)
def chunk_by_length(sections, size=800):
    chunks = []
    for place, text in sections:
        for piece in split_text(text, size):
            chunks.append((place, piece))
    return chunks


# 글 하나를 size 이하 조각들로 자름. level: 지금 쓰는 SPLITTERS 번호
def split_text(text, size, level=0):
    if len(text) <= size:  # 이미 짧으면 그대로
        return [text]
    if level == len(SPLITTERS):  # 더 자를 곳이 없으면 글자 수로 고르게 자름 (801 → 401, 400)
        step = -(-len(text) // -(-len(text) // size))
        return [text[i:i + step] for i in range(0, len(text), step)]

    pattern, joiner = SPLITTERS[level]
    pieces = []
    current = ""  # 지금 채우고 있는 조각
    for part in re.split(pattern, text):
        if not part.strip():  # 빈 조각은 버림
            continue
        if len(part) > size:  # 이 단위 하나가 너무 길면 더 작은 단위로
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(split_text(part, size, level + 1))
        elif not current:  # 새 조각의 첫 부분
            current = part
        elif len(current) + len(joiner) + len(part) <= size:  # 이어 붙여도 size 이하면 붙임
            current += joiner + part
        else:  # 넘치면 지금 조각을 끝내고 새로 시작
            pieces.append(current)
            current = part
    if current:  # 마지막 조각
        pieces.append(current)
    return pieces