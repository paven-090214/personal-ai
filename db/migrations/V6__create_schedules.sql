-- 선생님의 일정: 그날이 지나면 끝나는 일 (해마다 같은 사실은 memories에)
-- 날짜와 시각은 한국 시간 기준
CREATE TABLE schedules (
    id          SERIAL PRIMARY KEY,
    day         DATE NOT NULL,                       -- 날짜
    start_time  TIME,                                -- 시작 시각 (모르면 NULL)
    title       TEXT NOT NULL,                       -- 할 일. 예: 치과
    note        TEXT,                                -- 덧붙인 말 (없으면 NULL)
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),  -- 저장한 시각
    deleted_at  TIMESTAMPTZ                          -- 취소(숨긴) 시각. NULL이면 보이는 일정
);