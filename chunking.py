from langchain_text_splitters import RecursiveCharacterTextSplitter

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


# 길게 쪼갤 때 자를 곳: 큰 단위부터 (문단 → 줄 → 문장 끝 → 띄어쓰기 → 글자). 정규식이라 is_separator_regex=True
# keep_separator="end": 구분자를 앞 조각 끝에 붙임
#   (False면 조각을 이을 때 정규식 글자가 본문에 들어가고, True면 다음 조각 앞에 붙어 딱 800자 문단이 799+1로 잘림)
# strip_whitespace=False: 코드 블록 중간에서 잘릴 때 다음 조각 첫 줄 들여쓰기를 지우지 않게 (끝 빈 줄은 아래에서 rstrip)
SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=800,     # 글자 수 (토큰 아님)
    chunk_overlap=0,    # 기본값이 200이라 꼭 0 (조각끼리 겹치지 않게)
    separators=[r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", " ", ""],
    is_separator_regex=True,
    keep_separator="end",
    strip_whitespace=False,
)


# [(위치, 글), ...]을 받아 800자 이하의 [(위치, 조각), ...]으로 자름
# 위치가 다른 부분끼리는 합치지 않음 (출처가 섞이지 않게)
def chunk_by_length(sections):
    chunks = []
    for place, text in sections:
        for piece in SPLITTER.split_text(text):
            if piece.strip():  # 공백뿐인 조각은 버림
                chunks.append((place, piece.rstrip()))  # 끝에 붙은 빈 줄만 지움 (앞 들여쓰기는 그대로)
    return chunks