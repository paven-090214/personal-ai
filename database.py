import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


def connect():
    load_dotenv(Path(__file__).with_name(".env"))
    try:
        return psycopg.connect(
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT"),
            dbname=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            autocommit=True,
        )
    except psycopg.OperationalError:
        print("기억 DB에 연결할 수 없어요. SSH 터널이 열려 있는지 확인하세요.")
        return None  # 연결 없음: 끌지 말지는 부른 쪽이 정함