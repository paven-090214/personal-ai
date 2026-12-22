-- 케이가 혼자 지내며 한 일 (행동 기록)
CREATE TABLE activities (
    id          SERIAL PRIMARY KEY,
    started_at  TIMESTAMPTZ NOT NULL,     -- 시작한 시각
    ended_at    TIMESTAMPTZ,              -- 끝난 시각 (하는 중이면 NULL)
    place       TEXT NOT NULL,            -- 한 곳
    action      TEXT NOT NULL,            -- 한 일
    said        TEXT,                     -- 소리 내어 한 말 (조용했으면 NULL)
    book        TEXT,                     -- 읽은 문서 제목 (안 읽었으면 NULL)
    page        INT,                      -- 읽은 부분 번호 (1부터)
    memory_ids  INT[],                    -- 떠올린 기억의 번호들
    thought     TEXT,                     -- 읽거나 떠올린 뒤 든 생각
    status      TEXT NOT NULL DEFAULT 'doing'
                CHECK (status IN ('doing', 'done', 'stopped'))  -- 하는 중, 끝냄, 멈춤
);