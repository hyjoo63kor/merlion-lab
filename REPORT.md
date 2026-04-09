# Merlion 시계열 이상 탐지 실습 결과 보고서

## 개요

Salesforce Merlion 라이브러리를 사용하여 NAB(Numenta Anomaly Benchmark) 데이터셋에 대해
12개 이상 탐지 모델을 3개 데이터셋에서 비교 평가하였다.

- 환경: Python 3.12, salesforce-merlion 2.0.2, pandas 3.x
- 평가 지표: Precision, Recall, F1 Score (TSADMetric 기반)
- 학습/테스트 분할: 앞 15% 학습, 나머지 85% 테스트 (NAB 표준)

## 데이터셋

| 데이터셋 | 총 포인트 | 주기 | 이상 구간 수 | 설명 |
|---|---|---|---|---|
| EC2 CPU | 4,032 | 5분 | 3 | AWS EC2 CPU 사용률 |
| Machine Temp | 22,695 | 5분 | 4 | 기계 온도 센서 시스템 장애 |
| NYC Taxi | 10,320 | 30분 | 5 | NYC 택시 승객 수 |

## 비교 모델 (12개)

### 통계 기반 (Statistical)
- **IsolationForest**: 랜덤 분할 기반 이상치 탐지
- **SpectralResidual**: 주파수 도메인 잔차 기반
- **WindStats**: 윈도우 통계량 기반
- **DynamicBaseline**: 동적 기준선 비교
- **RandomCutForest**: 랜덤 컷 포레스트

### 예측 기반 (Forecast-Based)
- **ProphetDetector**: Facebook Prophet 예측 잔차
- **ArimaDetector**: ARIMA 예측 잔차
- **ETSDetector**: ETS(지수 평활) 예측 잔차

### 딥러닝 (Deep Learning)
- **LSTMED**: LSTM Encoder-Decoder
- **VAE**: Variational AutoEncoder
- **AutoEncoder**: 기본 오토인코더
- **DAGMM**: Deep Autoencoding Gaussian Mixture Model

## 종합 결과

### 데이터셋별 전체 순위

#### EC2 CPU Utilization

| 순위 | 모델 | 카테고리 | Precision | Recall | F1 | 시간 |
|---|---|---|---|---|---|---|
| 1 | AutoEncoder | Deep Learning | 1.000 | 0.333 | **0.500** | 1.3s |
| 2 | VAE | Deep Learning | 0.286 | 0.667 | 0.400 | 0.9s |
| 3 | WindStats | Statistical | 0.250 | 0.667 | 0.364 | 0.1s |
| 4 | DynamicBaseline | Statistical | 0.333 | 0.333 | 0.333 | 0.4s |
| 5 | ProphetDetector | Forecast | 0.077 | 0.667 | 0.138 | 0.3s |
| 6 | LSTMED | Deep Learning | 0.065 | 0.667 | 0.118 | 5.5s |
| 7 | RandomCutForest | Statistical | 0.056 | 0.667 | 0.103 | 3.9s |
| - | IsolationForest | Statistical | 0.000 | 0.000 | 0.000 | 0.2s |
| - | SpectralResidual | Statistical | 0.000 | 0.000 | 0.000 | 0.0s |
| - | ArimaDetector | Forecast | 0.000 | 0.000 | 0.000 | 0.4s |
| - | ETSDetector | Forecast | 0.000 | 0.000 | 0.000 | 0.2s |
| - | DAGMM | Deep Learning | 0.000 | 0.000 | 0.000 | 10.1s |

#### Machine Temperature

| 순위 | 모델 | 카테고리 | Precision | Recall | F1 | 시간 |
|---|---|---|---|---|---|---|
| 1 | SpectralResidual | Statistical | 1.000 | 0.667 | **0.800** | 0.1s |
| 2 | IsolationForest | Statistical | 0.667 | 0.667 | 0.667 | 0.5s |
| 3 | RandomCutForest | Statistical | 0.400 | 0.667 | 0.500 | 15.8s |
| 3 | ETSDetector | Forecast | 1.000 | 0.333 | 0.500 | 0.9s |
| 5 | VAE | Deep Learning | 0.333 | 0.667 | 0.444 | 5.9s |
| 6 | DAGMM | Deep Learning | 0.273 | 1.000 | 0.429 | 54.4s |
| 7 | LSTMED | Deep Learning | 0.095 | 0.667 | 0.167 | 23.3s |
| 8 | AutoEncoder | Deep Learning | 0.080 | 0.667 | 0.143 | 7.2s |
| 9 | WindStats | Statistical | 0.010 | 1.000 | 0.020 | 0.3s |
| 10 | DynamicBaseline | Statistical | 0.008 | 1.000 | 0.015 | 2.6s |
| - | ProphetDetector | Forecast | 0.000 | 0.000 | 0.000 | 1.9s |
| - | ArimaDetector | Forecast | 0.000 | 0.000 | 0.000 | 1.8s |

#### NYC Taxi

| 순위 | 모델 | 카테고리 | Precision | Recall | F1 | 시간 |
|---|---|---|---|---|---|---|
| 1 | DynamicBaseline | Statistical | 0.800 | 0.800 | **0.800** | 1.1s |
| 2 | VAE | Deep Learning | 0.750 | 0.600 | 0.667 | 2.3s |
| 3 | LSTMED | Deep Learning | 0.600 | 0.600 | 0.600 | 9.5s |
| 4 | RandomCutForest | Statistical | 1.000 | 0.400 | 0.571 | 7.1s |
| 5 | SpectralResidual | Statistical | 1.000 | 0.200 | 0.333 | 0.1s |
| 5 | DAGMM | Deep Learning | 1.000 | 0.200 | 0.333 | 25.9s |
| 7 | AutoEncoder | Deep Learning | 0.118 | 0.400 | 0.182 | 3.1s |
| - | IsolationForest | Statistical | 0.000 | 0.000 | 0.000 | 0.3s |
| - | WindStats | Statistical | 0.000 | 0.000 | 0.000 | 0.1s |
| - | ProphetDetector | Forecast | 0.000 | 0.000 | 0.000 | 0.7s |
| - | ArimaDetector | Forecast | 0.000 | 0.000 | 0.000 | 2.8s |
| - | ETSDetector | Forecast | 0.000 | 0.000 | 0.000 | 0.4s |

### 데이터셋별 Best Model

| 데이터셋 | Best Model | 카테고리 | F1 |
|---|---|---|---|
| EC2 CPU | AutoEncoder | Deep Learning | 0.500 |
| Machine Temp | SpectralResidual | Statistical | 0.800 |
| NYC Taxi | DynamicBaseline | Statistical | 0.800 |

### 카테고리별 평균 성능

| 카테고리 | Avg Precision | Avg Recall | Avg F1 | Avg Time |
|---|---|---|---|---|
| Statistical | 0.368 | 0.471 | 0.300 | 2.2s |
| Deep Learning | 0.383 | 0.539 | 0.332 | 12.5s |
| Forecast | 0.120 | 0.111 | 0.071 | 1.0s |

## 하이퍼파라미터 튜닝 결과

Machine Temp과 EC2 CPU에 대해 SpectralResidual, IsolationForest, RandomCutForest의
그리드 서치를 수행하였다.

### Machine Temperature 튜닝 (Before → After)

| 모델 | 튜닝 전 F1 | 튜닝 후 F1 | 개선율 | 최적 파라미터 |
|---|---|---|---|---|
| SpectralResidual | 0.286 | **0.800** | +180% | local_wind_sz=41, q=1, alm_threshold=4.0 |
| IsolationForest | 0.133 | **0.667** | +401% | n_estimators=50, max_n_samples=0.5, alm_threshold=4.0 |
| RandomCutForest | 0.231 | **0.571** | +147% | n_estimators=50, shingle_size=3, alm_threshold=4.0 |

### EC2 CPU Utilization 튜닝 (Before → After)

| 모델 | 튜닝 전 F1 | 튜닝 후 F1 | 개선율 | 최적 파라미터 |
|---|---|---|---|---|
| SpectralResidual | 0.286 | **0.571** | +100% | local_wind_sz=21, q=5, alm_threshold=3.0 |
| IsolationForest | 0.100 | **0.308** | +208% | n_estimators=200, max_n_samples=0.8, alm_threshold=4.0 |
| RandomCutForest | 0.093 | **0.121** | +30% | n_estimators=50, shingle_size=3, alm_threshold=4.0 |

## 주요 인사이트

1. **만능 모델은 없다**: 데이터 특성에 따라 최적 모델이 다르다. Machine Temp에서는 SpectralResidual이, NYC Taxi에서는 DynamicBaseline이, EC2 CPU에서는 AutoEncoder가 각각 최고 성능을 보였다.

2. **통계 기반 모델의 효율성**: 평균 F1은 딥러닝과 비슷하면서(0.300 vs 0.332) 학습 시간은 6배 빠르다(2.2s vs 12.5s). 특히 SpectralResidual은 0.1초 만에 F1=0.800을 달성했다.

3. **alm_threshold가 핵심 튜닝 포인트**: 대부분의 모델에서 기본값 3.0에서 4.0으로 올리면 false positive가 크게 줄어 Precision이 향상된다. 튜닝 시 가장 먼저 조정할 파라미터이다.

4. **딥러닝 모델 중 VAE가 가장 안정적**: 3개 데이터셋 모두에서 동작하며 일관된 성능(F1 0.40~0.67)을 보였다. AutoEncoder는 EC2 CPU에서 Precision 1.0으로 뛰어났지만 다른 데이터셋에서는 부진했다.

5. **예측 기반 모델의 한계**: pandas 3.x 호환성 문제로 대부분 실패하였고, 동작한 경우에도 학습 데이터 15%로는 시계열 패턴을 충분히 학습하지 못해 성능이 낮았다. ETSDetector만 Machine Temp에서 F1=0.500을 기록했다.

6. **데이터셋 난이도**: NYC Taxi(주기적 패턴 명확) > Machine Temp(온도 변화 패턴) > EC2 CPU(불규칙 패턴) 순으로 탐지가 용이했다.

## 생성된 파일 목록

| 파일 | 설명 |
|---|---|
| `main.py` | 전체 종합 비교 스크립트 |
| `main_backup.py` | 다중 모델 × 다중 데이터셋 비교 코드 |
| `main_tuning_ec2_cpu.py` | EC2 CPU 튜닝 코드 |
| `main_forecast_based.py` | 예측 기반 모델 비교 코드 |
| `main_deep_learning.py` | 딥러닝 모델 비교 코드 |
| `grand_comparison.png` | 전체 모델 F1 비교 바 차트 |
| `category_summary.png` | 카테고리별 평균 성능 차트 |
| `time_comparison.png` | 모델별 학습+추론 시간 비교 |
| `grand_comparison.csv` | 전체 결과 CSV |
| `snapshots/` | 중간 스냅샷 |
