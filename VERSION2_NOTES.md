# Version 2 변경 기록

## 이식한 기능

- 유진님 코드 참고: 데이터 품질 요약표, 분석표 CSV 저장, 혼동행렬 CSV 저장 방식
- 다솔님 코드 참고: 테스트셋별 실제값·예측값·확률 저장 방식
- 추가 반영: 해석 가능한 파생변수 4개, EDA 2개, 카이제곱 검정과 Cramér's V

코드를 통째로 합치지 않고 기존 `main.py + src 모듈` 구조에 함수 단위로 이식했습니다.

## 검증 결과

- `python -m compileall -q main.py src tests`: 통과
- `python -m pytest tests -q`: **16 passed**
- 실제 Adult 데이터로 EDA·통계·시각화·모델 5종·저장/재로딩 통합 검증: 통과

현재 작업 환경에는 Polars와 PyArrow를 추가 설치할 수 없어 `main.py`의 Pandas/Polars 비교 단계와 Parquet 저장만 전체 실행으로 검증하지 못했습니다. 해당 코드는 초기 버전을 유지했으며 `requirements.txt` 설치 후 로컬 환경에서 다시 실행해야 합니다. PyArrow가 없으면 정제 데이터는 기존 방어 로직에 따라 CSV로 저장됩니다.

## 통합 검증에서 확인한 주요 값

- 정제 후 데이터: 32,537행
- 고소득 비율: 24.09%
- 근로시간 Welch t-test 평균 차이: 6.6305시간, Cohen's d=0.5518
- 교육 수준 × 소득 카이제곱 검정: Cramér's V=0.3689
- `C_engineered + LogisticRegression`: Accuracy 0.8580, F1 0.6792, PR-AUC 0.7886

이 값은 코드 정상 동작 확인용 결과이며 최종 보고서 결론은 활용 시나리오와 평가 기준을 정한 뒤 확정해야 합니다.
