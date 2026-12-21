-- 기억한 시각
-- 기존 기억은 언제 기억했는지 모르므로 NULL로 둠
ALTER TABLE memories ADD COLUMN created_at TIMESTAMPTZ;

-- 이제부터 새로 저장하는 기억은 DB가 지금 시각을 자동으로 채움
ALTER TABLE memories ALTER COLUMN created_at SET DEFAULT now();