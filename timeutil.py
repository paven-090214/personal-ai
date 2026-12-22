from datetime import datetime

WEEKDAYS = "월화수목금토일"


# 지금 시각 (한국 시간대를 붙임)
def now():
    return datetime.now().astimezone()


# 시각을 "2026-12-22 14:00 (화요일)"처럼 글로 씀
def to_text(t):
    return f"{t:%Y-%m-%d %H:%M} ({WEEKDAYS[t.weekday()]}요일)"