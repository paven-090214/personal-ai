-- 케이의 장기 기억 테이블
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE memories (
    id        SERIAL PRIMARY KEY,         -- 기억 번호 (자동 증가)
    content   TEXT NOT NULL UNIQUE,       -- 기억 문장 (같은 문장 중복 불가)
    embedding vector(768) NOT NULL        -- embeddinggemma 임베딩 (숫자 768개)
);