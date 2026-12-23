-- 행동 기록에 읽은 문서의 번호와 판(revision)을 붙임 (책갈피를 문서 번호 기준으로)
-- 옛 기록은 둘 다 NULL로 두고, book(제목)·page는 그대로 둠 (그때 읽은 이름 보존)
ALTER TABLE activities
    ADD COLUMN document_id INT REFERENCES documents(id) ON DELETE SET NULL,  -- 읽은 문서. 문서를 지우면 비워짐 (기록은 남음)
    ADD COLUMN revision    INT CHECK (revision > 0);                         -- 그때 문서의 revision. 바뀌면 책갈피를 처음부터