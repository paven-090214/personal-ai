from pathlib import Path

import requests

import documents
import files
from embedding import embed_document
from ingest import INDEX_VERSION

# PC 파일 하나를 책장(문서 DB)에 넣음. 모델과 도구는 모름 (허락 창과 글로 바꾸는 건 tools.py가 함)
# look으로 무엇을 할지 먼저 보고, 허락받은 뒤 put으로 넣음
MAX_PIECES = 2000  # 한 파일에서 넣을 최대 조각 수. 넘으면 넣지 않음 (임베딩이 오래 걸리고 검색 결과를 혼자 차지하지 않게)


# 이 파일이 책장에서 가질 이름과 출처. library 폴더 안의 파일은 ingest와 같은 이름을 써서 둘이 되지 않게 함
def place_of(real):
    library = documents.library_dir().resolve()
    if real.is_relative_to(library):
        return {"path": real.relative_to(library).as_posix(), "device_id": None, "source_path": None}
    folder = real.parent.name  # 바로 윗폴더만. 전체 경로를 쓰면 Users 같은 말도 검색에 걸림
    return {"path": f"{folder}/{real.name}" if folder else real.name,
            "device_id": files.DEVICE_ID, "source_path": str(real)}


# 책장 문서의 원본 파일 위치. 다른 기기에 있거나 없는 문서면 None. 파일이 아직 있는지는 look이 봄
def original_of(document_id):
    doc = documents.find(document_id)
    if doc is None or doc["device_id"] not in (None, files.DEVICE_ID):
        return None
    return doc["source_path"] or str(documents.library_dir() / doc["path"])  # library 문서는 source_path가 없음


# 기기에서 넣은 문서의 원본 파일이 지금 어떤지
# here: 그 자리에 있음 / gone: 정말 없어짐 / elsewhere: 다른 기기에 있어 모름 / unknown: 뽑은 USB나 못 여는 폴더라 모름
def original_state(doc):
    if doc["device_id"] != files.DEVICE_ID:
        return "elsewhere"
    source = Path(doc["source_path"])
    if source.anchor.upper() not in files.drives():
        return "unknown"
    try:
        source.lstat()
    except FileNotFoundError:
        return "gone"
    except OSError:
        return "unknown"
    return "here"


# 파일을 넣으면 무슨 일이 생기는지 보기만 함. 아무것도 바꾸지 않음 → {"status": 결과, ...}
# ok: 넣을 수 있음. action은 new(새로 넣기), update(다시 처리), restore(뺀 문서 되살리기), move(옮긴 파일로 보고 위치 바꾸기)
# same: 이미 그대로 있음 / twin: 내용이 같은 다른 문서가 있음 (path: 그 문서)
# missing, blocked, failed: files.read와 같음
def look(path):
    try:
        real = files.locate(path)
        if real is None or not files.can_open(real):
            return {"status": "blocked"}
        file_hash = files.hash_of(real)
    except FileNotFoundError:
        return {"status": "missing"}
    except (OSError, ValueError) as error:
        return {"status": "failed", "reason": f"{type(error).__name__}: {error}"}

    place = place_of(real)
    old = documents.find_source(**place)
    plan = {"status": "ok", "real": str(real), "hash": file_hash, "old": old, **place}
    fresh = old and old["file_hash"] == file_hash and old["index_version"] == INDEX_VERSION
    if old and old["deleted_at"] is None:
        return {"status": "same", "path": old["path"]} if fresh else {**plan, "action": "update"}

    twin = documents.find_same(file_hash)
    if twin and old is None and place["device_id"] and original_state(twin) == "gone":
        return {**plan, "action": "move", "old": twin}
    if twin:
        return {"status": "twin", "path": twin["path"]}
    if fresh:
        return {**plan, "action": "restore"}
    return {**plan, "action": "update" if old else "new"}


# look이 ok로 준 것(plan)대로 넣음 → {"status": 결과, ...}. ok가 아니면 책장은 그대로
# changed: look으로 본 뒤에 내용이 바뀜 / empty: 글자가 없음 / long: 조각이 너무 많음 (total)
# missing, blocked, offline, failed: files.read와 같음
def put(plan):
    real = Path(plan["real"])
    restoring = plan["action"] == "restore"
    try:
        pieces = [] if restoring else files.load(real)  # 되살릴 문서의 조각은 책장에 남아 있음
        now = files.hash_of(real)  # 글을 꺼낸 뒤에 잼: 꺼내는 도중에 바뀐 것도 알아챔
    except FileNotFoundError:
        return {"status": "missing"}
    except requests.ConnectionError:  # OSError의 한 종류라서 아래보다 먼저 있어야 함
        return {"status": "offline"}
    except (OSError, ValueError) as error:
        return {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
    if pieces is None:
        return {"status": "blocked"}
    if now != plan["hash"]:
        return {"status": "changed"}
    if restoring:
        documents.restore(plan["old"]["id"])
        return {"status": "ok"}
    if not pieces:
        return {"status": "empty"}
    if len(pieces) > MAX_PIECES:  # 오래 걸리는 임베딩 전에 멈춤
        return {"status": "long", "total": len(pieces)}
    vectors = [embed_document(documents.format_chunk(plan["path"], place, text)) for place, text in pieces]
    documents.save(plan["path"], real.stem, plan["hash"], INDEX_VERSION, pieces, vectors, plan["old"],
                   plan["device_id"], plan["source_path"])
    return {"status": "ok", "total": len(pieces)}