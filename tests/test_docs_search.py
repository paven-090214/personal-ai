# search_code 시험. tmp_path(임시 폴더)를 프로젝트 폴더로 씀
import pytest

import docs_search
import files


# 임시 폴더는 AppData 아래라 원래는 막혀서, 건너뛸 폴더를 비움
@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "SKIP_DIRS", set())
    monkeypatch.setattr(docs_search, "BASE", tmp_path)
    monkeypatch.setattr(docs_search, "DOCS", tmp_path / "docs")
    (tmp_path / "보통.py").write_text("찾을말 = 1", encoding="utf-8")
    return tmp_path


def test_막은_폴더와_파일은_찾지_않음(project, monkeypatch):
    (project / "개인").mkdir()
    (project / "개인" / "일기.md").write_text("찾을말 숨긴말", encoding="utf-8")
    (project / "비밀.md").write_text("찾을말 숨긴말", encoding="utf-8")
    monkeypatch.setattr(files, "BLOCK", ["개인", "비밀.md"])
    assert docs_search.search_code("찾을말") == "모두 1줄 찾음\n보통.py:1: 찾을말 = 1"
    assert docs_search.search_code("숨긴말") == "찾지 못했음"  # 막은 곳은 못 읽은 개수에도 안 셈


def test_열쇠나_못_읽는_파일은_건너뛰고_알림(project):
    key = "-----BEGIN " + "PRIVATE KEY-----"  # 나눠 적음: 붙여 적으면 이 시험 파일도 열쇠 파일로 잡힘
    (project / "가열쇠.md").write_text(key + "\n찾을말 숨긴말", encoding="utf-8")
    (project / "나깨짐.md").write_bytes("찾을말".encode("cp949"))
    text = docs_search.search_code("찾을말")
    assert "모두 1줄 찾음" in text and "2개는 못 봤음" in text  # 찾았을 때도 알림
    assert "2개는 못 봤음" in docs_search.search_code("숨긴말")


def test_빈_말은_찾지_않음(project):
    assert docs_search.search_code(" ").startswith("오류")


def test_docs에서는_design만_찾음(project):
    for name in ("docs/design.md", "docs/todo.md", "docs/옛것/design2.md", "todo.md"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text("메모말", encoding="utf-8")
    found = docs_search.search_code("메모말").replace("\\", "/")
    assert found == "모두 2줄 찾음\ntodo.md:1: 메모말\ndocs/design.md:1: 메모말"


def test_많으면_모두_몇_줄인지_알림(project):
    (project / "많음.py").write_text("여러말\n" * 12, encoding="utf-8")
    first, *lines = docs_search.search_code("여러말").splitlines()
    assert "모두 12줄" in first and "앞의 10개만" in first and len(lines) == 10
    (project / "많음.py").write_text("여러말\n" * 10, encoding="utf-8")
    assert docs_search.search_code("여러말").splitlines()[0] == "모두 10줄 찾음"




# 걸리면 search_code가 그 파일을 못 보고, 못 찾을 때마다 "못 읽은 파일"이 붙음
def test_프로젝트_코드는_열쇠_파일로_잡히지_않음():
    code = [*docs_search.BASE.glob("*.py"), *docs_search.BASE.glob("tests/*.py")]
    assert [path.name for path in code if files.has_key(path)] == []