# 책장에 넣기 시험. 파일은 임시 폴더의 진짜 파일, 책장 DB와 임베딩은 가짜
import pytest

import documents
import files
import shelf


# 가짜 책장: 문서를 목록에 둠. documents의 함수 대신 씀
class FakeShelf:
    def __init__(self):
        self.docs = []

    def find_source(self, path, device_id, source_path):
        key = ("path", path) if device_id is None else ("source_path", source_path)
        return next((doc for doc in self.docs if doc["device_id"] == device_id and doc[key[0]] == key[1]), None)

    def find_same(self, file_hash):
        return next((doc for doc in self.docs if doc["file_hash"] == file_hash and doc["deleted_at"] is None), None)

    def find(self, document_id):
        return next((doc for doc in self.docs if doc["id"] == document_id), None)

    def restore(self, document_id):
        self.docs[document_id]["deleted_at"] = None
        
    def remove(self, document_id):
        doc = self.find(document_id)
        if doc is None or doc["device_id"] is None or doc["deleted_at"]:
            return False
        doc["deleted_at"] = "방금"
        return True

    def save(self, path, title, file_hash, index_version, chunks, vectors, old, device_id, source_path):
        doc = old or {"id": len(self.docs)}
        doc.update({"path": path, "file_hash": file_hash, "index_version": index_version, "chunks": chunks,
                    "device_id": device_id, "source_path": source_path, "deleted_at": None})
        if old is None:
            self.docs.append(doc)


@pytest.fixture
def books(monkeypatch):
    fake = FakeShelf()
    for name in ("find", "find_source", "find_same", "restore", "remove", "save"):
        monkeypatch.setattr(documents, name, getattr(fake, name))
    monkeypatch.setattr(shelf, "embed_document", lambda text: [0.0])
    return fake


# 임시 폴더는 AppData 아래라 원래는 막혀서, 건너뛸 폴더를 비움
@pytest.fixture
def note(tmp_path, monkeypatch, books):
    monkeypatch.setattr(files, "SKIP_DIRS", set())
    monkeypatch.setattr(documents, "library_dir", lambda: tmp_path / "library")
    for folder in ("운영체제", "백업", "library/학교"):
        (tmp_path / folder).mkdir(parents=True)
    path = tmp_path / "운영체제" / "Note.md"
    path.write_text("프로세스", encoding="utf-8")
    return path


# 보고 넣기. 넣을 수 없으면 본 결과를 돌려줌
def add(path):
    plan = shelf.look(path)
    return (plan["action"], shelf.put(plan)["status"]) if plan["status"] == "ok" else plan["status"]


def test_새_파일을_넣고_두_번은_넣지_않음(note, books):
    assert shelf.look(note)["action"] == "new" and books.docs == []  # 보기만 해서는 안 바뀜
    assert add(note) == ("new", "ok")
    doc, = books.docs
    assert (doc["path"], doc["device_id"], doc["source_path"]) == ("운영체제/Note.md", files.DEVICE_ID, str(note.resolve()))
    assert add(note) == "same"


@pytest.mark.skipif(files.os.name != "nt", reason="윈도우만 대소문자를 가리지 않음")
def test_대소문자만_다르게_적어도_같은_파일(note, books):
    add(note)
    assert add(str(note).lower()) == "same"


def test_고친_파일은_같은_문서를_다시_처리(note, books):
    add(note)
    note.write_text("스레드", encoding="utf-8")
    assert add(note) == ("update", "ok")
    assert [doc["chunks"] for doc in books.docs] == [[("", "스레드")]]

# 못 보는 것(다른 기기, 뽑은 USB, 못 여는 폴더)을 없어졌다고 하지 않음
def test_원본이_없어진_것과_모르는_것을_나눔(note, books, monkeypatch):
    def locked(path):
        raise PermissionError

    add(note)
    doc = books.docs[0]
    assert shelf.original_state(doc) == "here"
    assert shelf.original_state({**doc, "device_id": "노트북"}) == "elsewhere"
    with monkeypatch.context() as patch:
        patch.setattr(files, "drives", lambda: [])
        assert shelf.original_state(doc) == "unknown"
    with monkeypatch.context() as patch:
        patch.setattr(shelf.Path, "lstat", locked)
        assert shelf.original_state(doc) == "unknown"
    note.unlink()
    assert shelf.original_state(doc) == "gone"


def test_뺀_문서는_그대로면_되살리고_바뀌었으면_다시_처리(note, books):
    add(note)
    books.docs[0]["deleted_at"] = "어제"
    assert add(note) == ("restore", "ok")
    books.docs[0]["deleted_at"] = "어제"
    note.write_text("스레드", encoding="utf-8")
    assert add(note) == ("update", "ok")
    assert len(books.docs) == 1 and books.docs[0]["deleted_at"] is None


def test_복사한_파일은_또_넣지_않고_옮긴_파일은_위치를_바꿈(note, books, tmp_path):
    add(note)
    copy = tmp_path / "백업" / "Note.md"
    copy.write_bytes(note.read_bytes())
    assert shelf.look(copy) == {"status": "twin", "path": "운영체제/Note.md"}
    note.unlink()
    assert add(copy) == ("move", "ok")
    assert [(doc["path"], doc["source_path"]) for doc in books.docs] == [("백업/Note.md", str(copy.resolve()))]


# 원본이 안 보여도 옮긴 것으로 치지 않음: 뽑은 USB, 다른 기기
@pytest.mark.parametrize("change", [{"source_path": "?:\\Note.md"}, {"device_id": "노트북"}])
def test_원본에_못_닿으면_옮긴_것으로_보지_않음(note, books, tmp_path, change):
    add(note)
    copy = note.rename(tmp_path / "백업" / "Note.md")
    books.docs[0].update(change)
    assert add(copy) == "twin"


def test_library_안의_파일은_library_문서로(note, books, tmp_path):
    inside = note.rename(tmp_path / "library" / "학교" / "Note.md")
    assert add(inside) == ("new", "ok")
    doc, = books.docs
    assert (doc["path"], doc["device_id"], doc["source_path"]) == ("학교/Note.md", None, None)


def test_본_뒤에_바뀐_파일은_넣지_않음(note, books):
    plan = shelf.look(note)
    stamp = note.stat()
    note.write_text("프로그램", encoding="utf-8")  # 크기가 같고, 고친 시각도 되돌려 놓음
    files.os.utime(note, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert files.stamp_of(note) == [stamp.st_mtime_ns, stamp.st_size]
    assert shelf.put(plan) == {"status": "changed"} and books.docs == []


def test_글자가_없거나_너무_길면_넣지_않음(note, books, monkeypatch):
    note.write_text("가" * 800 + "\n\n" + "나" * 800, encoding="utf-8")
    monkeypatch.setattr(shelf, "MAX_PIECES", 1)
    monkeypatch.setattr(shelf, "embed_document", lambda text: pytest.fail("임베딩하면 안 됨"))
    assert shelf.put(shelf.look(note)) == {"status": "long", "total": 2}
    note.write_text(" ", encoding="utf-8")
    assert add(note) == ("new", "empty") and books.docs == []


def test_임베딩에_실패하면_옛_내용이_남음(note, books, monkeypatch):
    add(note)
    note.write_text("스레드", encoding="utf-8")

    def fail(text):
        raise ConnectionError("Ollama 꺼짐")

    monkeypatch.setattr(shelf, "embed_document", fail)
    with pytest.raises(ConnectionError):
        add(note)
    assert books.docs[0]["chunks"] == [("", "프로세스")]


def test_막은_곳과_열쇠와_없는_파일은_넣지_않음(note, books, monkeypatch):
    assert add(note.with_name("없음.md")) == "missing"
    monkeypatch.setattr(files, "BLOCK", ["운영체제"])
    assert add(note) == "blocked"
    monkeypatch.setattr(files, "BLOCK", [])
    note.write_text("-----BEGIN " + "PRIVATE KEY-----", encoding="utf-8")  # 나눠 적음: 붙여 적으면 이 시험 파일도 열쇠 파일로 잡힘
    assert add(note) == "blocked" and books.docs == []


def test_되살리기_전에도_파일이_바뀌었는지_봄(note, books):
    add(note)
    books.docs[0]["deleted_at"] = "어제"
    plan = shelf.look(note)
    note.write_text("스레드", encoding="utf-8")
    assert plan["action"] == "restore" and shelf.put(plan) == {"status": "changed"}
    assert books.docs[0]["deleted_at"] == "어제"
