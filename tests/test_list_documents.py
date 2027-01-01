# 책장 목록 도구(list_documents) 시험. 책장 DB는 가짜
from datetime import datetime, timezone

import pytest

import documents
import files
from test_file_tools import run


def doc(number, device_id=None, path="ROADMAP.md"):
    return {"id": number, "path": path, "source": "device" if device_id else "library", "device_id": device_id,
            "revision": 1, "updated_at": datetime(2026, 12, 29, 20, 0, tzinfo=timezone.utc)}  # 한국은 30일 새벽 5시


# 목록 도구를 한 번 부름 → (모델이 받은 글, list_page가 받은 값들). result: list_page가 돌려줄 것
@pytest.fixture
def ask(monkeypatch):
    def run_once(result, **args):
        asked = []
        monkeypatch.setattr(documents, "list_page", lambda *values: asked.append(values) or result)
        return run([[("list_documents", args)]])["messages"][-2].text, asked
    return run_once


def test_번호와_출처와_한국_날짜를_보여_줌(ask):
    text, asked = ask({"total": 3, "docs": [doc(29, files.DEVICE_ID, "홈서버/봇.md"), doc(1), doc(30, "laptop")]})
    assert asked == [([], 1)] and "모두 3개" in text and "쪽" not in text
    assert f"문서 29: 홈서버/봇.md ({files.DEVICE_NAME}에서 넣음, 2026-12-30)" in text
    assert "문서 1: ROADMAP.md (library 폴더, 2026-12-30)" in text and "(laptop에서 넣음" in text


def test_이름은_다듬어서_찾음(ask):
    text, asked = ask({"total": 1, "docs": [doc(1)]}, query="RoadMap  MD, 로드맵,")
    assert asked == [([["roadmap", "md"], ["로드맵"]], 1)] and "'RoadMap  MD, 로드맵,' 이름의" in text


@pytest.mark.parametrize("total, page, expected", [
    (20, 1, "모두 20개 있음\n"), (21, 1, "2쪽 중 1쪽만"), (21, 2, "2쪽 중 2쪽만"), (20, 2, "오류: 1쪽까지만")])
def test_쪽을_나눠_보여_줌(ask, total, page, expected):
    text, asked = ask({"total": total, "docs": [doc(1)]}, page=page)
    assert expected in text and asked == [([], page)]


def test_0쪽은_DB에_묻지_않음(ask):
    text, asked = ask(None, page=0)
    assert "오류" in text and asked == []


def test_없는_것과_모르는_것을_나눠_알림(ask):
    empty = {"total": 0, "docs": []}
    assert ask(empty)[0] == "책장에 문서가 없음"
    assert "이름만 찾아봤음" in ask(empty, query="운영체제")[0]
    assert "모름" in ask(None)[0]  # DB 연결이 끊김