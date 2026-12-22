from pathlib import Path

from langchain_text_splitters import ExperimentalMarkdownSyntaxTextSplitter


# 파일 종류에 맞는 읽개로 읽어 [(위치, 글), ...]을 돌려줌
# 모든 읽개가 이 모양을 지킴 (md는 제목, 나중에 pdf는 쪽, pptx는 슬라이드가 위치)
def read(path):
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"읽을 수 없는 파일 종류: {path.suffix}")
    return reader(path)


# 제목(#~######)마다 나눔. 빈 줄과 들여쓰기는 그대로 둠 (다음 단계에서 문단으로 자르려면 필요)
MD_SPLITTER = ExperimentalMarkdownSyntaxTextSplitter()


# 마크다운: 제목마다 나누고, 위치에는 상위 제목까지 " > "로 이어 적음
def read_md(path):
    sections = []
    for doc in MD_SPLITTER.split_text(Path(path).read_text(encoding="utf-8")):
        heads = [doc.metadata[key] for key in sorted(doc.metadata) if key.startswith("Header ")]
        text = doc.page_content.strip()
        if text:
            sections.append((" > ".join(heads), text))
    return sections


# 확장자 → 읽개. 새 종류는 여기에 한 줄씩 더함 (.txt, .pdf ...)
READERS = {".md": read_md}