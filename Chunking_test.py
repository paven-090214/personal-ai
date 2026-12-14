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


from pathlib import Path

text = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
chunks = chunk_text(text)
print(len(chunks), "조각")