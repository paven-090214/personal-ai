import os
import re
from html.parser import HTMLParser
from pathlib import Path

import requests
from dotenv import load_dotenv
from langchain_text_splitters import ExperimentalMarkdownSyntaxTextSplitter

load_dotenv(Path(__file__).resolve().parent / ".env")
TIKA_URL = os.getenv("TIKA_URL") or "http://127.0.0.1:19998"  # 홈서버 Tika (SSH 터널)
TIKA_TIMEOUT = 120  # 초. 이만큼 답이 없으면 실패로 봄


# 파일을 읽어 [(위치, 글), ...]을 돌려줌. md는 read_md, 나머지는 모두 Tika
# 모든 읽개가 이 모양을 지킴 (위치: md·docx·html은 제목, pdf는 "12쪽", pptx는 "슬라이드 3", 모르면 "")
def read(path):
    path = Path(path)
    return READERS.get(path.suffix.lower(), read_tika)(path)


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


# Tika에게 파일을 보내고, 받은 XHTML을 [(위치, 글), ...]으로 바꿈
# 연결 실패, 시간 초과, 암호 걸린 문서, 빈 파일은 모두 오류를 냄 → 부른 쪽(ingest)이 실패로 처리
def read_tika(path):
    path = Path(path)
    suffix = path.suffix if path.suffix.isascii() else ""
    with open(path, "rb") as file:
        response = requests.put(
            f"{TIKA_URL}/rmeta/xml",
            data=file,
            headers={
                "Accept": "application/json",
                "maxEmbeddedResources": "0",  # 문서 속 그림 파일은 따로 읽지 않음
                # 확장자를 알려 줘야 cp949인 .c 같은 글자 파일을 알아봄
                "Content-Disposition": f'attachment; filename="file{suffix}"',
            },
            timeout=TIKA_TIMEOUT,
        )
    response.raise_for_status()
    document = response.json()[0]
    error = document.get("X-TIKA:EXCEPTION:container_exception")  # 실패해도 200으로 오므로 직접 확인
    if error:
        raise ValueError(f"Tika가 읽지 못함: {error.splitlines()[0]}")
    parser = TikaParser()
    parser.feed(document.get("X-TIKA:content") or "")
    parser.close()
    parser.save()
    return parser.sections


# Tika의 XHTML을 앞에서부터 읽으며 위치가 바뀔 때마다 부분을 나눔
class TikaParser(HTMLParser):
    BLOCKS = {"p", "pre", "div", "li", "tr", "dt", "dd", "table", "blockquote", "br"}  # 줄을 바꿀 태그
    HEADS = {"h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__()
        self.sections = []    # 결과 [(위치, 글), ...]
        self.place = ""       # 지금 위치
        self.parts = []       # 지금 위치에서 모으는 글 조각
        self.heads = {}       # 지금까지의 상위 제목 {1: "2장", 2: "시스템 콜"}
        self.count = 0        # 쪽·슬라이드 번호. 0이면 쪽이 없는 문서
        self.in_row = False   # 표의 줄 안인지
        self.in_cell = False  # 표의 칸 안인지

    # 모은 글을 지금 위치로 저장하고 비움
    def save(self):
        lines = [line.rstrip() for line in "".join(self.parts).splitlines()]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n")  # 앞 들여쓰기는 남김
        if text.strip():
            self.sections.append((self.place, text))
        self.parts = []

    def new_line(self):
        if self.in_cell:
            self.parts.append(" ")  # 표의 한 칸 안에서는 줄을 바꾸지 않음
        elif self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    # 여는 태그(<p>, <table> ...)를 만날 때마다 불림
    def handle_starttag(self, tag, attrs):
        kind = dict(attrs).get("class")
        if tag == "body":
            self.parts = []  # 앞에 있던 <title>은 본문이 아니라 버림
        elif tag == "div" and kind in ("page", "slide-content"):
            self.save()
            self.count += 1
            self.place = f"{self.count}쪽" if kind == "page" else f"슬라이드 {self.count}"
        elif tag in self.HEADS and not self.count:
            self.save()  # 제목 앞까지 저장. 이제부터 모이는 글은 제목
        elif tag in ("td", "th"):
            if self.parts and not self.parts[-1].endswith("\n"):
                self.parts.append(" | ")
            self.in_cell = True
        elif tag in self.BLOCKS:
            self.new_line()
            if tag == "tr":
                self.in_row = True

    # 닫는 태그(</p>, </table> ...)를 만날 때마다 불림
    def handle_endtag(self, tag):
        if tag in self.HEADS and not self.count:
            level = int(tag[1])
            title = " ".join("".join(self.parts).split()).rstrip("¶ ")  # ¶: 노트북 html의 제목 링크
            self.parts = []
            self.heads = {k: v for k, v in self.heads.items() if k < level}
            if title:
                self.heads[level] = title
            self.place = " > ".join(self.heads.values())
        elif tag in ("td", "th"):
            self.in_cell = False
        elif tag == "tr":
            self.in_row = False
            self.new_line()
        elif tag in self.BLOCKS or tag in self.HEADS:
            self.new_line()

    # 태그 사이의 글을 만날 때마다 불림
    def handle_data(self, data):
        if self.in_cell or not self.in_row:  # 칸과 칸 사이의 공백은 버림
            self.parts.append(data)


# 따로 읽을 확장자. 여기 없는 종류는 모두 read_tika가 읽음
READERS = {".md": read_md}


# Tika가 있어야 읽는 파일인지 (따로 읽을 확장자가 아니면 모두 Tika)
def needs_tika(path):
    return Path(path).suffix.lower() not in READERS


# Tika 서버가 지금 대답하는지. 5초 안에 답이 없으면 꺼진 것으로 봄
def tika_alive():
    try:
        return requests.get(f"{TIKA_URL}/version", timeout=5).ok
    except requests.RequestException:
        return False