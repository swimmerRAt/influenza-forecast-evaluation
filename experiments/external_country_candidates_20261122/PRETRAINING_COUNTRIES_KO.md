# 사전학습 국가·지역 목록 — 실제 학습창 기준

현재 3개국 요약이 재사용하는 2026-11-19 홀드아웃 실행을 확인했다. 국가별 pretraining_split 파일에서 n_train > 0인 실제 사전학습 계열을 기준으로 집계했다. 홍콩은 별도 감시 지역으로 세고 미국 전국·HHS 10개 지역은 국가 집계에서 미국 하나로 합쳤다.

| 구분 | 국가·지역 수 | 감시계열 수 |
|---|---:|---:|
| 기존 전체 사전학습 원자료 | 59 | 69 |
| 현재 A1·A3 실제 사전학습 | 33 | 43 |
| 현재 A2·A4 실제 사전학습 | 7 | 17 |

## 현재 A1·A3 목록

Afghanistan, Bangladesh, Barbados, Bhutan, Brazil, Cambodia, Cameroon, Canada, Chile, Colombia, Côte d’Ivoire, Ethiopia, Ghana, Guatemala, Guinea, Honduras, HongKong, Indonesia, Japan, Lao People's Democratic Republic, Madagascar, Mongolia, Morocco, Niger, Nigeria, Oman, Paraguay, Senegal, Sierra Leone, Thailand, Togo, USA, Zambia

## 현재 A2·A4 목록

Canada, HongKong, Japan, Mongolia, Morocco, Oman, USA

## 기존 원자료에 있으나 현재 A1·A3 사전학습에 없는 목록

Australia, Austria, Belgium, Croatia, Czechia, Denmark, Estonia, Finland, France, Greece, Hungary, Iceland, Ireland, Latvia, Lithuania, Luxembourg, Malta, Mozambique, Netherlands, Norway, Panama, Poland, Romania, Slovakia, Slovenia, Spain

출처 관측을 2022-01-03 이전으로 제한하고, COVID 구간·유효 입력창 규칙을 적용했다. 대만·스위스·영국 전체·호주는 공통 사전학습 제외 대상이다. 호주 외 세 국가 라벨은 원래 공통 풀에도 없었다. 호주를 평가 평균에서 제외한 뒤에도 기존 체크포인트의 출처 제외 조건은 바뀌지 않았다.
Panama는 기간 필터 후 입력 CSV에는 238행이 남았지만 valid 행이 17개이며, 최종 사전학습 분할에는 포함되지 않았다. 따라서 source_audit.json의 retained_labels만 세면 실제 학습 국가를 과대계산한다.
대만·스위스·잉글랜드의 과거 관측을 각 대상국의 적응·미세조정에 쓰는 것은 공통 외부 사전학습과 구분한다. 한국 개발모델의 전체 자료집 및 이전 학습 이력을 현재 홀드아웃의 실제 출처 목록과 혼동하지 않는다.
프랑스는 기존 개발자료집에 있으나 이번 실제 사전학습에는 없다. 포르투갈과 중국 본토는 위 원자료·현재 학습 목록 모두에 없다. database/china_data.csv는 이름과 달리 홍콩 자료다.

## 근거

- ../external_multicountry_20261119/run_four_20261119/TW/pretraining_split_A1.csv
- ../external_multicountry_20261119/run_four_20261119/TW/pretraining_split_A2.csv
- ../external_multicountry_20261119/run_four_20261119/source_audit.json
- ../rerun_1011/data/panel/pretrain_big.csv

TW·CH·UK·AU·UK_annual의 A1 및 A2 사전학습 분할 파일 해시가 각각 동일함을 확인했다. 본 파일은 조회 결과이며 모델·실험 설정을 변경하지 않았다.
