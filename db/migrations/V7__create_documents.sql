-- 케이의 책장(library)에 있는 문서. 파일 하나에 한 줄
CREATE TABLE documents (
    id             SERIAL PRIMARY KEY,
    path           TEXT NOT NULL UNIQUE,                -- library 기준 상대 경로, / 로 씀. 예: 학교/운영체제.pdf
    title          TEXT NOT NULL,                       -- 보여 줄 이름 (파일 이름에서 확장자 뺀 것)
    file_hash      TEXT NOT NULL,                       -- 파일 내용의 지문 (sha256). 바뀌면 다시 처리
    index_version  INT NOT NULL,                        -- 처리한 방식의 버전 (ingest.py의 INDEX_VERSION)
    revision       INT NOT NULL DEFAULT 1,              -- 다시 처리할 때마다 +1. 책갈피를 처음으로 돌리는 기준
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),  -- 처음 넣은 시각
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),  -- 마지막으로 다시 처리한 시각
    deleted_at     TIMESTAMPTZ                          -- 폴더에서 빠져 숨긴 시각. NULL이면 보이는 문서
);

-- 문서를 자른 조각과 임베딩. 조각 하나에 한 줄
CREATE TABLE doc_chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,  -- 어느 문서의 조각인지
    chunk_index  INT NOT NULL,                  -- 문서 안의 순서 (0부터)
    location     TEXT NOT NULL DEFAULT '',      -- 위치. md는 "제목 > 제목", pdf는 "12쪽"
    content      TEXT NOT NULL,                 -- 조각 본문
    embedding    vector(768) NOT NULL,          -- embeddinggemma 임베딩
    UNIQUE (document_id, chunk_index)           -- 한 문서 안에서 같은 순서 번호는 하나만
);