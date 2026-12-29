-- 문서가 어디서 왔는지 적음. library 폴더에서 온 문서와, 케이가 허락받고 넣은 PC 파일을 나눔
-- 있던 문서는 모두 library로 채워짐 (조각과 임베딩은 그대로)
ALTER TABLE documents
    ADD COLUMN source       TEXT NOT NULL DEFAULT 'library',  -- library: library 폴더 / device: 기기의 파일
    ADD COLUMN device_id    TEXT,                             -- 원본이 있는 기기 (files.DEVICE_ID). library면 NULL
    ADD COLUMN source_path  TEXT,                             -- 그 기기에서의 전체 경로. library면 NULL
    ADD CONSTRAINT documents_source_check CHECK (
        (source = 'library' AND device_id IS NULL AND source_path IS NULL)
        OR (source = 'device' AND device_id IS NOT NULL AND source_path IS NOT NULL)
    );

-- path는 이제 검색하고 보여 줄 이름. 기기가 다르면 같은 이름이 있을 수 있어서, 출처마다 따로 겹침을 막음
ALTER TABLE documents DROP CONSTRAINT documents_path_key;
CREATE UNIQUE INDEX documents_library_key ON documents (path) WHERE source = 'library';
CREATE UNIQUE INDEX documents_device_key ON documents (device_id, source_path) WHERE source = 'device';