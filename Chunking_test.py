text = "JWT는 인증에 사용됩니다. JWT의 만료 시간은 1시간입니다. 만료된 토큰은 사용할 수 없습니다."

sentences = text.split(". ")

for i, sentence in enumerate(sentences):
    print(f"Chunk {i+1}: {sentence}")

def chunk_text(text, size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])  # start부터 size만큼 자르기
        start += size - overlap       # 다음 시작 위치
    return chunks

def chunk_by_heading(text):
    chunks = []
    for part in text.split("### "):  # "### "가 나올 때마다 자르기
        part = part.strip()          # 앞뒤 빈 줄 없애기
        if part:                     # 빈 조각은 버리기
            chunks.append(part)
    return chunks


from pathlib import Path

text = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
chunks = chunk_by_heading(text)
print(len(chunks), "조각")

from embedding_test import build_index, top_k_search

index = build_index(chunks)
for score, chunk in top_k_search("홈서버 사양이 어떻게 돼?", index, threshold=None):
    print("임베딩 결과 : ", round(score, 3), ", 청크 -> \n" + chunk)
    print("-----")