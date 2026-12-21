-- 항상 모델에 보여 줄 기억 표시 (프로필)
-- 기존 기억과 새 기억 모두 기본은 false: 검색으로만 찾음
ALTER TABLE memories ADD COLUMN pinned BOOLEAN NOT NULL DEFAULT false;