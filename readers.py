from pathlib import Path


# 파일 종류에 맞는 읽개로 읽어 [(위치, 글), ...]을 돌려줌
# 모든 읽개가 이 모양을 지킴 (md는 제목, 나중에 pdf는 쪽, pptx는 슬라이드가 위치)
def read(path):
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"읽을 수 없는 파일 종류: {path.suffix}")
    return reader(path)


# 마크다운: 제목(#~######)마다 나누고, 위치에는 상위 제목까지 " > "로 이어 적음
def read_md(path):
    sections = []    # 돌려줄 [(위치, 글), ...]
    heads = []       # 지금 위치의 제목들 [(단계, 제목), ...]. 앞이 높은 단계
    lines = []       # 지금 부분의 본문 줄
    in_code = False  # ``` 코드 블록 안인지

    # 모아 둔 본문을 한 부분으로 넣고 비움 (본문이 없으면 넣지 않음)
    def flush():
        text = "\n".join(lines).strip()
        if text:
            sections.append((" > ".join(title for _, title in heads), text))
        lines.clear()

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):  # 코드 블록이 열리거나 닫힘
            in_code = not in_code
        level = len(line) - len(line.lstrip("#"))  # 줄 맨 앞 # 개수
        if not in_code and 1 <= level <= 6 and line[level:level + 1] == " ":  # 제목 줄
            flush()
            while heads and heads[-1][0] >= level:  # 같거나 낮은 단계 제목은 빼고
                heads.pop()
            heads.append((level, line[level:].strip()))  # 새 제목을 넣음
        else:
            lines.append(line)
    flush()  # 마지막 부분
    return sections


# 확장자 → 읽개. 새 종류는 여기에 한 줄씩 더함 (.txt, .pdf ...)
READERS = {".md": read_md}