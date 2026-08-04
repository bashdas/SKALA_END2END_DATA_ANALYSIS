"""전체 분석 파이프라인의 일일 정기 실행 일정을 관리한다."""

import logging
import subprocess
import time
from pathlib import Path

import schedule

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_analysis() -> None:
    """별도 프로세스로 run.py를 실행합니다."""
    try:
        subprocess.run(
            ["python", "run.py"],
            cwd=PROJECT_ROOT,
            check=True,
        )
        logging.info("정기 분석 실행 완료")
    except subprocess.CalledProcessError as error:
        logging.error("정기 분석 실행 실패: %s", error)


def main() -> None:
    """매일 오전 8시 실행 일정을 등록합니다."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    schedule.every().day.at("08:00").do(run_analysis)

    logging.info("스케줄러 시작: 매일 08:00")
    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    main()
