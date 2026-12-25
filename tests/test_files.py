# files.py 시험. tmp_path(시험용 임시 폴더)에 진짜 파일을 만들어 씀
import time

import pytest

import files


def test_종류를_가리지_않고_찾음(tmp_path):
    for name in ("배경.jpg", "게임.pak", "확장자없음", "과제.pdf", ".env", "~$과제.docx"):
        (tmp_path / name).write_text("글", encoding="utf-8")
    found, missed = files.scan(str(tmp_path))
    assert {file["name"] for file in found} == {"배경.jpg", "게임.pak", "확장자없음", "과제.pdf"}


def test_열쇠는_이름이_아니라_내용으로_알아봄(tmp_path):
    key, memo = tmp_path / "설정.json", tmp_path / "key.txt"
    key.write_text('{"private_key": "-----BEGIN ' 'PRIVATE KEY-----가짜"}', encoding="utf-8")
    memo.write_text("PRIVATE KEY는 비밀 열쇠라는 뜻", encoding="utf-8")
    assert files.has_key(key)
    assert not files.has_key(memo)


def test_종류는_이름의_끝으로_좁힘(tmp_path, monkeypatch):
    for name in ("a.tar.gz", "b.gz", "c.JPG", "jpg 설명.txt"):
        (tmp_path / name).write_text("글", encoding="utf-8")
    found, missed = files.scan(str(tmp_path))
    monkeypatch.setattr(files, "LISTS", {"시험": {"files": found}})

    def names(kinds):
        return {file["name"] for file in files.match("", kinds, None, None, "", ["시험"])}

    assert names({".jpg"}) == {"c.jpg"}
    assert names({".tar.gz"}) == {"a.tar.gz"}
    assert len(names(set())) == 4


def test_UTF16으로_저장한_열쇠도_알아봄(tmp_path):
    key = tmp_path / "key.txt"
    key.write_text("-----BEGIN " "PRIVATE KEY-----가짜", encoding="utf-16")
    assert files.has_key(key)


# C와 D가 있고, 목록에는 방금 뽑은 E도 남아 있는 컴퓨터. C는 훑기에 실패했고 D는 다시 훑는 중
@pytest.fixture
def computer(monkeypatch):
    def one(path):
        name = path.split("\\")[-1]
        return {"path": path, "text": files.simplify(path), "name": files.simplify(name), "modified": 0, "size": 1}

    monkeypatch.setattr(files, "drives", lambda: ["C:\\", "D:\\"])
    monkeypatch.setattr(files, "LAST_REFRESH", time.time())  # 못 찾아도 진짜 드라이브를 훑지 않게
    monkeypatch.setattr(files, "FAILED", {"C:\\"})
    monkeypatch.setattr(files, "BUSY", {"D:\\"})
    monkeypatch.setattr(files, "LISTS", {"C:\\": {"files": [one("C:\\d\\과제.pdf")], "missed": 3},
                                         "D:\\": {"files": [one("D:\\과제.pdf")], "missed": 0},
                                         "E:\\": {"files": [one("E:\\과제.pdf")], "missed": 0}})


def paths(result):
    return [file["path"] for file in result["files"]]


def test_말한_드라이브에서만_찾음(computer):
    result = files.find("과제", drive=files.find_drive("d"))
    assert paths(result) == ["D:\\과제.pdf"]
    assert result["failed"] == [] and result["missed"] == 0  # C의 문제는 알리지 않음


def test_뽑은_드라이브의_옛_목록은_보지_않음(computer):
    assert paths(files.find("과제")) == ["C:\\d\\과제.pdf", "D:\\과제.pdf"]
    assert files.find_drive("E") is None


def test_말한_드라이브가_뽑혔으면_못_봤다고_함(computer):
    result = files.find("과제", drive="E:\\")
    assert paths(result) == []
    assert result["failed"] == ["E:\\"]  # 없다가 아니라 못 봤다고 말하게


def test_기다리는_동안_뽑혀도_못_봤다고_함(computer, monkeypatch):
    monkeypatch.setattr(files, "LAST_REFRESH", 0)  # 못 찾으면 새로 훑고 기다리게
    monkeypatch.setattr(files, "refresh_all", lambda: None)
    monkeypatch.setattr(files, "wait", lambda seconds, drive: monkeypatch.setattr(files, "drives", lambda: ["C:\\"]))
    result = files.find("없는파일", drive="D:\\")
    assert result["failed"] == ["D:\\"] and result["waiting"] == []


def test_새로_훑는_중이면_못_찾았을_때만_알림(computer):
    result = files.find("없는파일", drive="D:\\")
    assert result["refreshing"] == ["D:\\"] and result["waiting"] == []
    assert files.find("과제", drive="D:\\")["refreshing"] == []


# 케이를 막 켜서 C의 목록만 있고 D는 처음 훑는 중일 때
def test_목록이_없는_드라이브는_늘_알림(computer, monkeypatch):
    monkeypatch.delitem(files.LISTS, "D:\\")
    for query in ("과제", "없는파일"):  # C에서 찾았을 때와 못 찾았을 때
        result = files.find(query)
        assert result["waiting"] == ["D:\\"] and result["refreshing"] == []


def test_말한_드라이브만_기다림(computer):
    assert files.wait(0.1, "C:\\")  # D를 훑는 중이어도 바로 끝남
    assert not files.wait(0.1, "D:\\")


def test_뺀_드라이브는_찾지_않음(monkeypatch):
    monkeypatch.setattr(files, "BLOCK", [files.drives()[0]])
    assert files.find_drive(files.BLOCK[0]) is None


# 조각이 여러 개인 진짜 md 파일. 임시 폴더는 AppData 아래라 원래는 막혀서, 건너뛸 폴더를 비움
@pytest.fixture
def note(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "SKIP_DIRS", set())
    path = tmp_path / "노트.md"
    path.write_text("\n\n".join(f"{i}번 문단 " + "가" * 700 for i in range(8)), encoding="utf-8")
    return path


def test_안_바뀐_파일은_이어서_읽음(note):
    first = files.read(note)
    second = files.read(note, first["next"], first["stamp"])
    assert not second["changed"]
    assert "0번 문단" in first["parts"][0][1] and "0번 문단" not in second["parts"][0][1]


def test_바뀐_파일은_처음부터_읽음(note):
    first = files.read(note)
    note.write_text("새로 넣은 문단\n\n" + note.read_text(encoding="utf-8"), encoding="utf-8")
    second = files.read(note, first["next"], first["stamp"])
    assert second["changed"] and second["stamp"] != first["stamp"]
    assert "새로 넣은 문단" in second["parts"][0][1]


def test_끝까지_읽은_파일은_바뀌었을_때만_다시_읽음(note, monkeypatch):
    stamp = files.read(note)["stamp"]
    opened = []
    real_read = files.readers.read
    monkeypatch.setattr(files.readers, "read", lambda path: opened.append(path) or real_read(path))
    assert files.read(note, None, stamp) == {"status": "end"}
    assert opened == []  # 그대로면 글을 다시 꺼내지 않음
    note.write_text("덧붙인 글", encoding="utf-8")
    assert files.read(note, None, stamp)["changed"]