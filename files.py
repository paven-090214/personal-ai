import hashlib
import os
import platform
import re
import threading
import time
import unicodedata
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv

import readers
import timeutil
from chunking import chunk_by_length

# 이 기기의 모든 드라이브에서 파일을 찾음. 읽기만 하고, 모델과 도구는 모름 (글로 바꾸는 건 tools.py가 함)
# 나중에 기기마다 도우미 서버로 띄울 수 있게, 파일은 (기기 번호, 전체 경로)로 구별함
load_dotenv(Path(__file__).resolve().parent / ".env")
DEVICE_ID = os.getenv("DEVICE_ID") or "main"  # 기기의 번호. 한번 정하면 바꾸지 않음
DEVICE_NAME = os.getenv("DEVICE_NAME") or f"{platform.system()} 컴퓨터"  # 케이가 부를 기기 이름. 예: 홈서버
BLOCK = [item.strip() for item in (os.getenv("FILE_BLOCK") or "").split(";") if item.strip()]  # 뺄 곳: 이름이나 전체 경로

# 비밀 열쇠의 시작 표시. 파일 종류를 가리지 않고 찾으므로, 열쇠는 읽기 직전에 내용으로 알아봄
# [F]: 이 줄이 자기 패턴에 걸려 files.py가 열쇠 파일로 잡히지 않게
KEY_MARK = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY|PuTTY-User-Key-[F]ile")  
# 프로그램이 쓰는 폴더. 막는 게 아니라 찾는 데 방해돼서 건너뜀 (appdata에는 브라우저 자료도 있음)
SKIP_DIRS = {"appdata", "node_modules", "__pycache__", "site-packages", "$recycle.bin"}
SKIP_TOP = {"windows", "program files", "program files (x86)", "programdata", "system volume information",
            "recovery", "proc", "sys", "dev"}  # 드라이브 바로 아래에 있을 때만 건너뜀
PYTHON_ENV = {"pyvenv.cfg", "conda-meta"}  # 이것이 있는 폴더는 파이썬 설치 폴더 (.venv, anaconda3)

REFRESH_SECONDS = 600  # 목록을 새로 만드는 간격
RETRY_SECONDS = 60     # 못 찾았을 때 다시 훑기는 이 시간에 한 번만
WAIT_SECONDS = 5       # 다시 훑을 때 기다려 주는 시간
READ_CHARS = 3000      # 한 번에 읽어 줄 글자 수
MAX_MB = 100           # 이보다 큰 파일은 읽지 않음 (홈서버 Tika와 메모리 보호)
LISTS = {}         # {드라이브: {"files": 파일들, "missed": 못 연 곳 수, "at": 다 훑은 시각, "seconds": 걸린 시간}}
BUSY = set()       # 지금 훑고 있는 드라이브
FAILED = set()     # 마지막 훑기에 실패한 드라이브 (빈 카드 리더기, 잠긴 드라이브 등)
LAST_REFRESH = 0   # 마지막으로 훑기를 시작한 시각
LOCK = threading.Lock()  # 위 셋을 보거나 바꾸는 짧은 순간에만 잠금 (훑는 동안에는 잠그지 않음)


# 견주기 좋게: 소문자로, 빈칸 없이. NFC: 맥에서 온 파일은 한글이 ㄱㅏ처럼 풀려 있어서 합침
def simplify(text):
    return "".join(unicodedata.normalize("NFC", text).lower().split())


# .env의 FILE_BLOCK에 적은 곳인지. \나 /가 있으면 전체 경로로, 없으면 이름으로 견줌
def is_blocked(path):
    name, full = simplify(os.path.basename(path)), os.path.normcase(path)
    for item in BLOCK:
        if "\\" in item or "/" in item:
            if full == os.path.normcase(os.path.normpath(item)):
                return True
        elif name == simplify(item):
            return True
    return False


# 지금 이 기기에 있는 드라이브 (뺀 것 말고). 윈도우는 ["C:\\", "D:\\"], 리눅스는 ["/"]
def drives():
    found = os.listdrives() if os.name == "nt" else ["/"]
    return [drive for drive in found if not is_blocked(drive)]


# 케이가 적은 드라이브 → 목록에 쓰는 이름. "d", "D:" → "D:\\". 없거나 뺀 드라이브면 None
def find_drive(text):
    letter = text.strip(" :\\/").lower()
    return next((drive for drive in drives() if drive.strip(":\\/").lower() == letter), None)


# 들어가서 훑을 폴더인지
def can_enter(path, top):
    name = os.path.basename(path).lower()
    return not (name.startswith(".") or name in SKIP_DIRS or (top and name in SKIP_TOP) or is_blocked(path))


# 목록에 넣을 파일인지. 종류는 가리지 않음. 점으로 시작하는 것(.env 등)과 ~$(Office 임시 파일)는 뺌
def can_list(path):
    return not os.path.basename(path).startswith(("~$", ".")) and not is_blocked(path)


# 파일 종류: "과제.PDF" → ".pdf". 없으면 ""
def kind_of(path):
    return os.path.splitext(path)[1].lower()


# 다른 곳으로 이어진 문(링크, 정션)인지. 따라가면 뺀 폴더나 프로젝트 밖으로 나갈 수 있음
# entry는 os.scandir가 준 것과 Path 둘 다 됨
def is_link(entry):
    return entry.is_symlink() or entry.is_junction()


# 드라이브 하나를 훑어 읽을 수 있는 파일을 모음 → (파일들, 못 연 곳 수). 드라이브를 못 열면 OSError
# 폴더나 파일 하나에 문제가 있으면 그것만 건너뜀
def scan(drive):
    files, missed, waiting = [], 0, [drive]
    while waiting:
        folder = waiting.pop()
        try:
            with os.scandir(folder) as found:
                entries = list(found)
        except OSError:
            if folder == drive:
                raise
            missed += 1
            continue
        if PYTHON_ENV & {entry.name for entry in entries}:
            continue
        for entry in entries:
            try:
                if is_link(entry):
                    continue
                if entry.is_dir():
                    if can_enter(entry.path, top=folder == drive):
                        waiting.append(entry.path)
                elif entry.is_file() and can_list(entry.path):
                    info = entry.stat()
                    files.append({"path": entry.path, "text": simplify(entry.path), "name": simplify(entry.name),
                                  "modified": info.st_mtime, "size": info.st_size})
            except OSError:  # 훑는 사이에 지워진 파일 등
                missed += 1
    return files, missed


# 드라이브 하나의 목록을 새로 만듦. 다 훑은 뒤 한 번에 바꾸고, 실패하면 옛 목록을 그대로 둠
def refresh(drive):
    try:
        start = time.perf_counter()
        files, missed = scan(drive)
        with LOCK:
            if drive in drives():  # 훑는 사이에 뽑은 USB면 넣지 않음. 확인과 넣기를 한 잠금 안에서
                LISTS[drive] = {"files": files, "missed": missed, "at": time.time(), "seconds": time.perf_counter() - start}
                FAILED.discard(drive)
    except OSError as error:
        with LOCK:
            FAILED.add(drive)
        print(f"  [파일] {drive} 훑기 실패, 옛 목록 유지 ({error})")
    finally:
        with LOCK:
            BUSY.discard(drive)


# 드라이브마다 일꾼(스레드)을 따로 보내 훑기 시작. 아직 훑고 있는 드라이브에는 또 보내지 않음
def refresh_all():
    global LAST_REFRESH
    now = drives()
    with LOCK:
        for gone in set(LISTS) - set(now):  # 뽑은 USB
            del LISTS[gone]
        todo = [drive for drive in now if drive not in BUSY]
        BUSY.update(todo)
        LAST_REFRESH = time.time()
    for drive in todo:
        threading.Thread(target=refresh, args=(drive,), daemon=True).start()  # daemon: 케이를 끄면 함께 꺼짐


# 훑기가 끝날 때까지 기다림. drive를 말하면 그 드라이브만. seconds가 지나면 그만 기다림 → 다 끝났는지
def wait(seconds, drive=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with LOCK:
            if not (BUSY & {drive} if drive else BUSY):
                return True
        time.sleep(0.05)
    return False


# 케이를 켤 때 한 번 부름: 뒤에서 목록을 만들고 REFRESH_SECONDS마다 새로 만듦
def start():
    lost = [item for item in BLOCK if ("\\" in item or "/" in item) and not os.path.exists(item)]
    if lost:
        print(f"  [파일] FILE_BLOCK에 적은 곳이 없음 (옮겼다면 지금은 안 빠짐): {', '.join(lost)}")

    def loop():
        while True:
            refresh_all()  # 끝나기를 기다리지 않음: 느린 드라이브가 있어도 나머지는 제때 새로 만듦
            time.sleep(REFRESH_SECONDS)

    threading.Thread(target=loop, daemon=True).start()


# 드라이브들(roots)의 목록에서 조건에 맞는 파일을 모두 찾음. 이름이 똑같은 것, 파일 이름에 낱말이 많은 것, 최근에 고친 것 순
def match(query, kinds, start, end, folder, roots):
    words = [simplify(word) for word in query.split()]
    places = [simplify(word) for word in folder.split()]
    whole = "".join(words)
    after = datetime.combine(start, datetime.min.time(), timeutil.KST).timestamp() if start else 0
    before = datetime.combine(end + timedelta(days=1), datetime.min.time(), timeutil.KST).timestamp() if end else float("inf")
    with LOCK:
        lists = [LISTS[drive]["files"] for drive in roots if drive in LISTS]  # 목록은 통째로만 바뀌므로, 꺼낸 뒤에는 잠그지 않아도 됨
    endings = tuple(kinds or [""])  # 종류는 이름의 끝으로 견줌 (.tar.gz도 됨). ""로 끝나는지는 늘 맞음
    found = [file for files in lists for file in files]
    for word in words:  # 낱말로 먼저 줄임. 파일이 약 20만 개라, 파일마다 조건을 다 보면 6배쯤 느림
        found = [file for file in found if word in file["text"]]
    found = [file for file in found
             if after <= file["modified"] < before
             and file["name"].endswith(endings)
             and all(place in file["text"][:-len(file["name"])] for place in places)]  # 이름을 뺀 앞부분 = 폴더
    found.sort(key=lambda file: (whole in (file["name"], os.path.splitext(file["name"])[0]),
                                 sum(word in file["name"] for word in words), file["modified"]), reverse=True)
    return found


# 이름으로 파일 찾기. 낱말이 폴더와 파일 이름에 모두 있는 것
# kinds: {".pdf"}처럼 종류를 좁힘 / start, end: 고친 날짜 범위(date, 양 끝 포함)
# drive: 이 드라이브에서만 찾음 (find_drive가 준 이름). 못 본 곳(waiting, failed, missed)도 그 드라이브 것만 알려 줌
# → {"files": 앞의 limit개, "total": 찾은 수,
#    "waiting": 한 번도 못 훑어 목록이 없는 드라이브. 파일이 있는지 없는지 모름
#    "refreshing": 옛 목록에는 없었고 지금 새로 훑는 중인 드라이브 (하나라도 찾았으면 넣지 않음),
#    "failed": 훑기에 실패한 드라이브, "missed": 권한 등으로 못 연 곳 수,
#    "kinds": 많은 종류 다섯과 그 수 [(".jpg", 1801), ...]}
def find(query="", kinds=None, start=None, end=None, folder="", drive=None, limit=10):
    began = time.perf_counter()

    def look():  # 볼 때마다 지금 있는 드라이브를 다시 물음. 뽑은 USB의 옛 목록은 보지 않음
        now = [root for root in drives() if drive in (None, root)]
        return now, match(query, kinds, start, end, folder, now)

    now, found = look()
    if not found and time.time() - LAST_REFRESH > RETRY_SECONDS:  # 방금 생긴 파일일 수 있음
        refresh_all()
        wait(WAIT_SECONDS, drive)
        now, found = look()
    gone = [drive] if drive and drive not in now else []  # 말한 드라이브가 그사이 뽑혔으면 못 본 곳으로 알림
    with LOCK:
        count = sum(len(LISTS[name]["files"]) for name in now if name in LISTS)
        failed = gone + [root for root in now if root in FAILED]
        waiting = [root for root in now if root not in FAILED and root not in LISTS]
        refreshing = [root for root in now if root not in FAILED and root in LISTS and root in BUSY and not found]
        missed = sum(LISTS[name]["missed"] for name in now if name in LISTS)
    print(f"  [파일] {count}개 중 {len(found)}개 찾음 ({(time.perf_counter() - began) * 1000:.0f}ms)"
          + (f", 아직 목록이 없음: {', '.join(waiting)}" if waiting else "")
          + (f", 새로 훑는 중: {', '.join(refreshing)}" if refreshing else ""))
    files = [{"device_id": DEVICE_ID, "path": file["path"], "size": file["size"],
              "modified": datetime.fromtimestamp(file["modified"], timeutil.KST)} for file in found[:limit]]
    return {"files": files, "total": len(found), "waiting": waiting, "refreshing": refreshing,
            "failed": failed, "missed": missed,
            "kinds": Counter(kind_of(file["path"]) or "확장자 없음" for file in found).most_common(5)}


# 읽어도 되는 곳인지: 파일과 모든 윗폴더를 훑을 때와 같은 규칙(can_list, can_enter)으로 검사
def can_read(path):
    drive = Path(path.anchor)
    folders = [folder for folder in path.parents if folder != drive]
    return (not is_blocked(drive) and can_list(path)
            and all(can_enter(folder, top=folder.parent == drive) for folder in folders))


# 비밀 열쇠가 든 파일인지. 확장자가 없거나 json 안에 든 열쇠도 알아봄. 앞의 64KB만 봄
def has_key(path):
    with open(path, "rb") as file:
        head = file.read(65_536).replace(b"\0", b"")  # UTF-16은 영어 글자마다 빈 바이트가 끼어 있어 빼고 견줌
    return KEY_MARK.search(head) is not None


# 읽어도 되는 파일인지 보고 진짜 위치를 돌려줌. 읽으면 안 되는 곳이면 None
def locate(path):
    given = Path(os.path.normpath(path))  # D:\ok\..\개인을 D:\개인으로 (..으로 돌아가는 것 막기)
    if not can_read(given):
        return None
    if given.anchor.upper() not in drives():
        raise FileNotFoundError(given.anchor)  # 뽑은 USB 등. 네트워크 경로도 여기서 멈춤
    real = given.resolve(strict=True)  # 링크를 따라간 진짜 위치. 없는 파일이면 FileNotFoundError
    return real if can_read(real) else None


# 파일의 도장: [고친 시각, 크기]. 하나라도 다르면 그사이 바뀐 파일
# (튜플)이 아니라 [리스트]: json에 저장했다 꺼내면 리스트가 되므로, 튜플이면 안 바뀐 파일도 다르다고 나옴
def stamp_of(real):
    info = real.stat()
    return [info.st_mtime_ns, info.st_size]


# 파일 내용의 지문 (sha256). 도장과 달리 내용을 다 읽으므로, 허락받은 그 내용인지 확실히 알 수 있음
def hash_of(real):
    with open(real, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# locate가 준 파일을 열어도 되는지. 비밀 열쇠가 든 파일이면 False, 너무 크면 ValueError
def can_open(real):
    if real.stat().st_size > MAX_MB * 1_000_000:
        raise ValueError(f"{MAX_MB}MB보다 큰 파일")
    return not has_key(real)


# locate가 준 파일을 열어 800자 이하 조각들로 → [(위치, 글), ...]. 비밀 열쇠가 든 파일이면 None
def load(real):
    if not can_open(real):  # 홈서버(Tika)로 보내기 전에 막음
        return None
    return chunk_by_length(readers.read(real))


# start번 조각부터 READ_CHARS까지 모음 → ([(위치, 글), ...], 다음 시작 번호). 끝까지 읽었으면 번호가 None
def take(pieces, start):
    parts, size, index = [], 0, start
    while index < len(pieces) and size + len(pieces[index][1]) <= READ_CHARS:
        place, text = pieces[index]
        if parts and parts[-1][0] == place:  # 같은 쪽이면 이어 붙임
            parts[-1] = (place, parts[-1][1] + "\n" + text)
        else:
            parts.append((place, text))
        size += len(text)
        index += 1
    return parts, index if index < len(pieces) else None


# 파일을 start번 조각부터 읽음 → {"status": 결과, ...}. start가 None이면 끝까지 읽은 파일
# stamp: 지난번에 읽을 때의 도장. 지금과 다르면 조각 번호가 밀렸을 수 있어 처음부터 읽음. None이면 견주지 않음
# ok: 읽음 (parts, next: 다음 시작 번호, total: 전체 조각 수, stamp: 지금 도장, changed: 바뀌어서 처음부터 읽었는지)
# end: 더 읽을 것이 없음 / empty: 글자가 없음 (스캔한 PDF 등)
# missing: 파일이 없음 / blocked: 읽지 않기로 한 곳 / offline: Tika에 연결 안 됨 / failed: 그 밖의 실패 (reason)
def read(path, start=0, stamp=None):
    if start is not None and start < 0:  # 파이썬에서 pieces[-1]은 마지막 조각이라, 막지 않으면 엉뚱한 곳을 읽음
        return {"status": "failed", "reason": "시작 번호는 0부터임"}
    began = time.perf_counter()
    try:
        real = locate(path)
        if real is None:
            return {"status": "blocked"}
        now = stamp_of(real)  # 글을 꺼내기 전에 봄: 꺼내는 도중에 바뀌면 다음번에 알아챔
        changed = stamp is not None and stamp != now
        if changed:
            start = 0
        elif start is None:  # 끝까지 읽었고 그대로임. 글을 다시 꺼낼 필요 없음
            return {"status": "end"}
        pieces = load(real)
    except FileNotFoundError:
        return {"status": "missing"}
    except requests.ConnectionError:  # OSError의 한 종류라서 아래보다 먼저 있어야 함
        return {"status": "offline"}
    except (OSError, ValueError) as error:  # 권한 없음, 암호 걸린 문서, 시간 초과 등
        return {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
    if pieces is None:
        return {"status": "blocked"}
    if not pieces:
        return {"status": "empty"}
    if start >= len(pieces):
        return {"status": "end"}
    parts, following = take(pieces, start)
    print(f"  [파일] {os.path.basename(path)} {start}번부터 읽음 (전체 {len(pieces)}조각, {time.perf_counter() - began:.1f}초)")
    return {"status": "ok", "parts": parts, "next": following, "total": len(pieces), "stamp": now, "changed": changed}