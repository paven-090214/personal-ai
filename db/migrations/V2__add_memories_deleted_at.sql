-- 기억 숨기기(soft delete): 행을 지우지 않고 지운 시각만 표시
ALTER TABLE memories ADD COLUMN deleted_at TIMESTAMPTZ;  -- NULL이면 보이는 기억

-- 테이블 전체에서 같은 문장을 막던 규칙을 지우고
ALTER TABLE memories DROP CONSTRAINT memories_content_key;

-- 보이는 기억 안에서만 같은 문장을 막음 (숨긴 문장은 다시 기억시킬 수 있음)
-- memories 테이블에서 삭제되지 않은 기억들은 content가 서로 중복되지 않도록 제한하되, 
-- 삭제된 기억은 중복 검사에서 제외한다.
CREATE UNIQUE INDEX memories_content_active_key
    ON memories (content)
    WHERE deleted_at IS NULL;