# 금융환경 변화와 운용모형 연구 재현

[한국어 연구보고서](REPORT.md)에 각 실험의 가설, 사건 선정, 해석과 운용 판단을 담았다. 아래 명령은 이 디렉터리에서 실행한다. 기준 환경은 Linux, Python 3.12다. 계산에는 동봉한 CSV만 필요하다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study.py
python evidence.py
python verify.py
```

## 자료 취득과 단위

- 실제 ETF 가격은 Yahoo Finance 배당·분할 조정종가를 보관한 공개 사본에서 추출했다. SPY는 미국 대형주, IEF·TLT는 미국 중기·장기 국채, GLD·DBC는 금과 광범위 원자재, XLE·XLK·XLF는 에너지·기술·금융 섹터다. 거래일을 채우거나 결측을 보간하지 않았다. [고정 버전](https://github.com/manisahni/marketdata/tree/05fee83dc091e75cd27d03bd813432298246c4a9)
- French 자료는 FFresearch의 고정 버전에서 미국·일별·시가가중·배당포함 수익률을 추출한 뒤 49개 공식 산업 라벨로 제한했다. 사본 작성기는 동명 산업을 결합할 때 가장 세분된 분류를 우선한다. 퍼센트 원자료를 100으로 나눴다. [French 원출처](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [수익률 사본](https://github.com/bautheac/FFresearch/tree/588a8622a0a41a9e0e8fba02bd7b4b76af0c61a1)
- 원자료부터 다시 추출하려면 인터넷이 연결된 환경에서 `python -m pip install pyreadr==0.5.9` 후 `python prepare.py`를 먼저 실행한다. 등록된 `FRED_API_KEY`, `ALPHA_VANTAGE_API_KEY`를 이용한 독립 대조는 `python api_check.py`로 실행한다. 이 환경에서는 두 서비스에 연결할 수 없어 API 대조는 미검증이다. 키 값·요청 주소·원문 오류를 출력하거나 파일에 저장하지 않는다.
- `data/etf_adjusted_close.csv`와 `ff49_returns.csv`는 2017-12-01~2023-12-29의 실제 가격과 일별 단순수익률이다. `gfc_stress_returns.csv`는 2008-09-15~12-31의 실제 ETF 동시 수익률이다. `simulated_returns.csv.gz`는 실험 3의 가상 수익률이다. 열 이름은 상품과 연간 오차 표준편차다. copies에서는 token0부터 연속 번호를, mixed에서는 짝수 token과 홀수 new를 added 미만까지 사용한다. 난수 시드는 상품마다 7200+번호다. 시나리오별 열을 복원하는 함수는 `study.scenario`다.
- 결과 CSV에서 수익률·비용·비중·변동성은 소수다(0.01 = 1%). vol은 일별 표본 표준편차 × √252, mdd는 구간 시작 직전 순자산을 포함한 최저 고점 대비 손실(음수), net_return은 비용 후 누적수익이다. 비용률은 거래 직전 평가자산 기준이며 말일 강제 청산은 없다. 별도 이자·세금·시장충격은 가정하지 않았다.

## 실험별 결과 파일

| 파일(results/) | 관측 단위와 읽는 방법 |
|---|---|
| exp1_summary.csv | 기간·배분·추정 방식별 24행. var_hits는 실제 비용 전 손실이 예측 VaR를 넘은 일수, vol_gap은 실현 연변동성에서 사전 연변동성을 뺀 값이다. |
| exp1_daily.csv | 날짜별 비용 전후 수익, 매매비용, 95% 역사적 VaR·ES, 학습창 최악손실(train_worst), 2008년 스트레스 손실(stress), 사전 연변동성. |
| exp1_weights.csv | 매월 목표 비중, 마지막 학습일, 직전 목표와의 차이, 시장가격 변동을 반영한 거래 비중. |
| exp1_matched_risk.csv | 같은 배분 경로에 고정·순차 위험창을 각각 적용한 48행. tail_real과 tail_pred_es는 해당 VaR 초과일에 한한 실제 평균 손실과 예측 ES다. quantile_loss는 95% 분위수의 핀볼 손실로 낮을수록 좋다. 초과일 표본은 추정창에 따라 달라진다. |
| exp2_samples.csv | draw별 산업 목록. 10·30개는 12회, 49개는 1회. 각 추출에서 창·방법은 동일 산업 집합을 공유한다. |
| exp2_matrix.csv | 분기별 원 표본 공분산 랭크·조건수. 랭크 부족은 inf다. |
| exp2_scores.csv | 표본·산업 수·추정창·방법·기간별 비용 후 성과, 거래비용 및 평균 비중 변화. mean_target_l1은 해당 구간 리밸런싱의 목표 간 절대차 합 평균. 거래가 없으면 공란이다. 충격 구간의 비용은 해당 기간 실제 매매분만 포함한다. |
| exp2_paired.csv | 동일 순열 10→30 및 30→49의 지표 변화(큰 집합−작은 집합). delta_mdd가 양수면 낙폭이 완화됐다. 49개 결과는 공통 참조값이다. |
| exp3_scores.csv | 상품 추가 수·유형·오차 수준·배분·기간별 성과, 세 요인의 실현 베타와 결정계수, 연환산 잔차 변동성. |
| exp3_pca.csv | 시나리오·기간별 상관행렬 PCA. pc1은 첫 고유값의 분산 비중, effective_rank는 분산 비중 분포의 엔트로피 지수 exp(−Σ p log p)다. |
| figures/ (상위 디렉터리) | shock-risk.png, industry-vol.png, token-exposure.png. evidence.py가 CSV로 다시 그린다. |

## 계산 세부사항

- 전체 표본외 구간은 2019~2023년 1,258거래일이다. 252일 창을 확보한 뒤 첫 달부터 시작했다. 실험 1·3은 매월, 실험 2는 분기마다 리밸런싱한다. 비교 대상끼리는 같은 주기를 쓴다. 실험 1의 충격 구간은 별도 출발 계좌이고 실험 2·3은 전체 계좌의 구간 실적이다.
- GMV는 비음수·합계 1 제약의 이차계획이다. 축소는 Ledoit–Wolf의 스케일된 단위행렬 목표, RMT는 표본 상관 고유값의 Marchenko–Pastur 상한 (1+√(N/(T−1)))² 이하를 평균으로 치환한 뒤 대각을 1로 정규화하고 원 표준편차로 환원하는 규칙이다. 시장 자료의 독립동일분포를 보장하는 검정은 아니다.
- HRP는 상관거리 √((1−ρ)/2), 평균연결, 덴드로그램 순서 이분 및 군집 내 역분산 비중의 분산으로 배분한다. NCO는 같은 트리를 floor(√N)개 군집(최소 2개)으로 자르고 내부와 군집 사이에서 각각 장기전용 GMV를 푼다. 군집 수와 연결법에 따라 결과가 달라질 수 있다. 최소 CVaR 배분은 경험적 95% 꼬리손실을 선형계획으로 최소화한다. 위험 진단 ES는 VaR 이상 표본의 평균이므로 유한표본 LP와 경계값 처리에 작은 차이가 있다.
- 실험 3의 바스켓은 주식(산업 ETF 포함), 채권, 원자재에 각각 ⅓을 배분하고 그 안에서 동일비중을 준다. 신규 혼합상품은 최대 노출인 주식 바스켓으로 분류한다. 노출한도 전략에서는 혼합상품을 60/30/10으로 분해한다. 한도는 리밸런싱 시점 기준이다. 사후 회귀는 절편을 포함한 ETF 비용 전 포트폴리오 수익의 SPY·IEF·GLD 수익률 회귀다. 세 요인은 거래 가능한 대용변수이며, 모든 경제적 위험을 설명하지는 않는다.
- 기준 CSV와 소스는 SHA256SUMS에 기록했다. 최초 압축 해제 직후 `sha256sum -c SHA256SUMS`로 전달본을 확인할 수 있다. 재실행 시 라이브러리·플랫폼별 최적화 오차는 끝자리까지 일치하지 않을 수 있다.
