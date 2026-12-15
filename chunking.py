def chunk_by_heading(text, heading="### "): # 마크다운 제목 ### 뒤에 반드시 한 칸을 띄움
    chunks = []
    for part in text.split("\n" + heading):  # "### "가 나올 때마다 자르기
        part = part.strip()          # 앞뒤 빈 줄 없애기
        if part:                     # 빈 조각은 버리기
            chunks.append(part)
    return chunks