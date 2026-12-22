import ctypes

# 이 시간(초) 넘게 입력이 없으면 자리에 없다고 봄
AWAY_AFTER = 600


# Windows가 마지막 입력 시각을 적어 줄 빈칸
class LastInput(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


# 마지막으로 키보드나 마우스를 쓴 뒤 지난 시간(초)
def idle_seconds():
    info = LastInput()
    info.cbSize = ctypes.sizeof(info)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info))
    now = ctypes.windll.kernel32.GetTickCount()
    return ((now - info.dwTime) & 0xFFFFFFFF) / 1000


def is_away():
    return idle_seconds() >= AWAY_AFTER


# 케이에게 보여 줄 선생님의 상태
def describe(returned, away):
    if returned:
        return "방금 자리로 돌아옴"
    if away:
        return f"자리에 없는 것 같음 ({idle_seconds() / 60:.0f}분째 컴퓨터를 안 씀)"
    return "자리에 있음 (컴퓨터를 쓰는 중)"