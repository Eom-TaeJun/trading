# 신영증권 운용 면접을 위한 다섯 가지 실험

[1·4번 후속 연구 — 군집 방식별 백테스트와 ETF·온체인 바스켓 비용](followup/README.md)

[연구보고서](REPORT.md) · [차트](figures) · [표·백테스트 결과](results) · [관측 데이터](data)

Python 3.12에서 아래 순서로 실행한다. 원자료를 동봉했으며 오프라인 재계산이 가능하다. equity.py의 2,000차원 분기 최적화에는 몇 분이 걸린다.

```bash
python -m pip install -r requirements.txt
python equity.py
python products.py
python factors.py
python evidence.py
python validate.py
```

**원자료 계보**

- us_prices와 ipo_prices는 Google Finance 역사적 OHLCV를 수록한 Feng 등의 공개 아카이브에서 Close를 추출했다. 2015년 6월 26일 Russell 3000 명단과 티커를 대조했다. 과거 종목 식별자는 이름 변경·합병·상장폐지를 완전히 추적하지 못한다. 원본 압축을 내려받은 뒤 `python extract_us.py 원본.zip`으로 추출할 수 있다. [주가 아카이브](https://github.com/fulifeng/Temporal_Relational_Stock_Ranking/tree/master/data/google_finance) · [당시 구성 명단](https://github.com/kact998/Russell3000Components/blob/main/20150626.csv)
- core와 etfs는 기존 연구에서 사용한 동일 저장소의 기본 및 확장 수정종가 패널이다. 기본 패널은 2026-11-20, 확장 패널은 08-20까지다. proxy_prices는 별도 수정종가 사본으로 07-17까지다. 서로 다른 스냅샷의 가격 수준을 연결하지 않았다. [기본·확장 패널](https://github.com/manisahni/marketdata/tree/05fee83dc091e75cd27d03bd813432298246c4a9) · [가치 ETF 자료](https://github.com/HerdingAI/stock-price-returns/blob/main/output/daily_prices.parquet) · [SPY 거래량](https://github.com/stevenmangineer2026/trinity-data-public/blob/main/lly_landscape_ohlcv/SPY_daily_6y.csv)
- 티커별 파일에는 Stock Analysis 역사표에서 추출한 거래일, 종가, 수정종가, 거래량이 있다. ETF 주소는 `https://stockanalysis.com/etf/{소문자티커}/history/`, 주식은 경로의 etf 대신 stocks를 쓴다. 모든 상품의 관측 종료일이 같지는 않다. 사례 실험은 공통 거래일만 비교한다. [ZJAN](https://stockanalysis.com/etf/zjan/history/) · [ANT](https://stockanalysis.com/stocks/ant/history/) · [SPCX](https://stockanalysis.com/stocks/spcx/history/)
- FRED 표에서 추출한 DGS2·DGS10·DFII10·SOFR·BAMLH0A0HYM2·DTB3는 % 단위, DEXKOUS는 달러당 원이다. 공식 휴일 결측값을 숫자로 변환하지 않았다. 원천 파일별 실제 첫날·종료일이 다르다. 환율 사본 krw는 교차 확인용이다. [FRED](https://fred.stlouisfed.org/) · [일별 환율 사본](https://github.com/datasets/exchange-rates)
- yield_quotes.csv와 fundamentals.csv에는 각 관측의 정의·날짜·출처 URL이 있다. USDY 월말 시세는 Coinlib, SGOV는 수정종가를 썼다. [USDY 월말 시세](https://coinlib.io/coin/USDY/Ondo-US-Dollar-Yield/history) · [SGOV](https://stockanalysis.com/etf/sgov/history/)
- terms.csv는 발행사 공개 표의 gross cap·버퍼·시작 기준점·종료일이다. ZNOV는 2026년 11월 갱신 조건을 SEC에서 보완했다. 같은 ETF의 여러 행은 서로 다른 기간이다. 옵션 만기구조를 설명하는 표와 ETF의 일별 평가가격을 분리했다. [발행사 조건표](https://www.innovatoretfs.com/define/etfs/) · [ZNOV 갱신 공시](https://www.sec.gov/Archives/edgar/data/1415726/000121390026114546/ea0309404-02_497.htm)
- 기존 등록 환경변수로 Alpha Vantage·FRED 연결을 재시도했으나 API 연결은 이루어지지 않았다. 공개 열람 및 저장소 스냅샷을 사용했다. 키는 파일·로그에 기록하지 않았다.

**결과 읽기**

stock_blocks의 error는 예측 연변동성−다음 분기 실현 연변동성이다. abs_error는 절대오차다. turnover는 거래 직전 비중과 목표비중 차이 절대값 합의 절반이며 최초 자금 투입도 포함한다. l1은 직전 목표비중과 새 목표비중 간 절대차 합으로 최초 분기는 제외한다. fees는 매수·매도 각각 5bp의 비용이다. stock_daily는 비용 반영 일별 수익률이고 stocks의 vol은 전체 비용 후 연환산 변동성이다. 모든 표의 원파일은 소수 단위다. 매 분기 최대 252일 자료가 존재하고 과거 극단 변동 필터를 통과한 종목을 같은 난수 순서로 중첩 추출했다. 예측 시점 이후 상장폐지 여부를 선별 조건으로 쓰지 않았다. 결측은 보유 중 마지막 관측 가격으로 평가해 유동성 왜곡이 생길 수 있다.

ipo_cases는 상장별 학습·검증 날짜·동종기업·세 지표의 예측과 실현값을 기록한다. 표준편차 및 상관은 단순 일수익률 기준, 베타는 SPY와의 표본 공분산을 SPY 분산으로 나눴다. 초기 수익률 5·10·20개 뒤 60개를 평가해 창이 서로 겹친다. 독립 실험 21건으로 보지 않는다. recent_ipos는 이번에 확보한 범위이며 SPCX의 상장 처음부터의 총 누적 관측 수와 다르다.

basket.csv의 수익과 낙폭에는 최초 매수 및 리밸런싱 비용을 반영했다. 변동성·상승/하락 참여율은 진입 다음 날부터 일별 수익 기준이다. 참여율은 SPY 수익 부호별 조건부 일평균 수익의 비율이다. 투자자 주문은 프로토타입의 사용자 입력 횟수이고 시장 내부 주문 수는 별도다. 최초 투자금 1, 말일 청산 없음. 토큰 수수료·스프레드·가스·수탁 비용은 실제 견적을 확보하지 못해 기본 비교에서 제외했다.

market_states의 변화는 각 원천 최근 21개 관측 전 대비다. price/ratio는 변화율 %, level은 원 단위 차이(금리 %p, VIX 포인트)다. fundamentals는 공시 뒤에만 알 수 있어 백테스트 신호로 사용하지 않았다. factor_contributions의 return_contribution은 월간 일별 산술 수익 기여 합계이며 risk_share는 예측 분산의 오일러 기여도다. 요인 간 상관을 반영해 음수가 가능하다. 두 분해는 단위가 다르다. 포트폴리오는 일정 비중 위험진단용 60% XLK·40% IEF이고 독립적인 매매전략 수익으로 해석하지 않는다.
