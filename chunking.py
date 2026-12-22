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