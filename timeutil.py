from datetime import datetime
from zoneinfo import ZoneInfo

WEEKDAYS = "월화수목금토일"
KST = ZoneInfo("Asia/Seoul")  # 한국 시간대. 어느 PC, 서버에서 돌려도 같음


# 지금 시각 (한국 시간)
def now():
    return datetime.now(KST)


# 시각을 "2026-12-22 14:00 (화요일)"처럼 글로 씀
def to_text(t):
    return f"{t:%Y-%m-%d %H:%M} ({WEEKDAYS[t.weekday()]}요일)"