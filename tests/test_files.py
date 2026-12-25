# files.py 시험. tmp_path(시험용 임시 폴더)에 진짜 파일을 만들어 씀
import files


def test_종류를_가리지_않고_찾음(tmp_path):
    for name in ("배경.jpg", "게임.pak", "확장자없음", "과제.pdf", ".env", "~$과제.docx"):
        (tmp_path / name).write_text("글", encoding="utf-8")
    found, missed = files.scan(str(tmp_path))
    assert {file["name"] for file in found} == {"배경.jpg", "게임.pak", "확장자없음", "과제.pdf"}


def test_열쇠는_이름이_아니라_내용으로_알아봄(tmp_path):
    key, memo = tmp_path / "설정.json", tmp_path / "key.txt"
    key.write_text('{"private_key": "-----BEGIN PRIVATE KEY-----가짜"}', encoding="utf-8")
    memo.write_text("PRIVATE KEY는 비밀 열쇠라는 뜻", encoding="utf-8")
    assert files.has_key(key)
    assert not files.has_key(memo)


def test_종류는_이름의_끝으로_좁힘(tmp_path, monkeypatch):
    for name in ("a.tar.gz", "b.gz", "c.JPG", "jpg 설명.txt"):
        (tmp_path / name).write_text("글", encoding="utf-8")
    found, missed = files.scan(str(tmp_path))
    monkeypatch.setattr(files, "LISTS", {"시험": {"files": found}})

    def names(kinds):
        return {file["name"] for file in files.match("", kinds, None, None, "")}

    assert names({".jpg"}) == {"c.jpg"}
    assert names({".tar.gz"}) == {"a.tar.gz"}
    assert len(names(set())) == 4


def test_UTF16으로_저장한_열쇠도_알아봄(tmp_path):
    key = tmp_path / "key.txt"
    key.write_text("-----BEGIN PRIVATE KEY-----가짜", encoding="utf-16")
    assert files.has_key(key)