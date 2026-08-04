"""Adult 원본 데이터를 독립적으로 준비하는 보조 실행 모듈."""

from src.config import DATA_URL, RAW_DATA_PATH, ensure_project_directories
from src.data import ensure_dataset


def main() -> None:
    """원본 데이터 파일을 준비하고 경로를 출력합니다."""
    ensure_project_directories()
    path = ensure_dataset(
        RAW_DATA_PATH,
        DATA_URL,
        allow_download=True,
    )
    print(f"데이터 준비 완료: {path}")


if __name__ == "__main__":
    main()
