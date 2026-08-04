# 노트북 운영 원칙

이 디렉터리는 EDA 실험과 발표용 분석을 분리 관리한다.

검증된 로직은 노트북에 중복 작성하지 않고 `src/`의 재사용 함수로 통합한다.
프로젝트 루트에서 Jupyter를 실행하면 다음과 같이 모듈을 불러올 수 있다.

```python
from src.data import load_with_pandas, clean_pandas
from src.analysis import compute_descriptive_statistics
```

전체 자동화 파이프라인의 실행 진입점은 `python run.py`이다.
