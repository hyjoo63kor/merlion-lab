# Merlion Lab

Salesforce Merlion을 사용한 시계열 이상 탐지(Anomaly Detection) 실습 프로젝트.
NAB(Numenta Anomaly Benchmark) 데이터셋에 대해 12개 모델을 비교 평가한다.

## 요구사항

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) (패키지 매니저)

## 설치 및 실행

```bash
# 의존성 설치
uv sync

# ts_datasets 설치 (NAB 데이터 로더, 최초 1회)
git clone --depth 1 https://github.com/salesforce/Merlion.git tmp/_merlion_repo
uv pip install -e tmp/_merlion_repo/ts_datasets/

# 전체 모델 종합 비교 실행 (기본: ec2_cpu, machine_temp, nyc_taxi)
uv run python main.py

# 특정 데이터셋만 실행
uv run python main.py ec2_cpu
uv run python main.py machine_temp nyc_taxi
```

## 사용 가능한 데이터셋

| 키 | 설명 |
|---|---|
| `ec2_cpu` | AWS EC2 CPU 사용률 |
| `machine_temp` | 기계 온도 센서 (시스템 장애) |
| `nyc_taxi` | NYC 택시 승객 수 |

NAB 데이터는 첫 실행 시 자동 다운로드되어 `data/nab/`에 저장된다.

## 비교 모델 (12개)

| 카테고리 | 모델 |
|---|---|
| 통계 기반 | IsolationForest, SpectralResidual, WindStats, DynamicBaseline, RandomCutForest |
| 예측 기반 | ProphetDetector, ArimaDetector, ETSDetector |
| 딥러닝 | LSTMED, VAE, AutoEncoder, DAGMM |

## 폴더 구조

```
merlion-lab/
├── main.py              # 전체 종합 비교 스크립트
├── pyproject.toml       # 프로젝트 설정 및 의존성
├── README.md            # 이 파일
├── REPORT.md            # 실습 결과 보고서
├── uv.lock
├── results/             # 실행 결과 출력
│   ├── grand_comparison.png   # 전체 모델 F1 비교 차트
│   ├── grand_comparison.csv   # 전체 결과 데이터
│   ├── category_summary.png   # 카테고리별 평균 성능
│   └── time_comparison.png    # 모델별 학습 시간 비교
├── data/nab/            # NAB 데이터셋 (자동 다운로드)
└── tmp/                 # 중간 산출물 및 백업
    ├── main_backup.py          # 다중 모델 비교 코드
    ├── main_tuning_ec2_cpu.py  # EC2 CPU 튜닝 코드
    ├── main_forecast_based.py  # 예측 기반 모델 비교 코드
    ├── main_deep_learning.py   # 딥러닝 모델 비교 코드
    ├── snapshots/              # 중간 스냅샷
    └── *.png                   # 중간 단계 차트들
```

## 결과 요약

데이터셋별 Best Model:

| 데이터셋 | Best Model | 카테고리 | F1 |
|---|---|---|---|
| EC2 CPU | AutoEncoder | Deep Learning | 0.500 |
| Machine Temp | SpectralResidual | Statistical | 0.800 |
| NYC Taxi | DynamicBaseline | Statistical | 0.800 |

상세 결과는 [REPORT.md](REPORT.md) 참조.
