# 추가 국가 ILI 홀드아웃 후보 조사 — 2026-11-22

## 결론

현재 3개국(대만·스위스·잉글랜드)에 추가할 후보는 있다. **자료 준비의 용이성은 프랑스, 기존 국가 목록에 없던 추가 평가의 가치는 포르투갈을 우선 검토한다.** 중국 본토는 공식 주보에서 정확한 ILI%를 복원할 수 있는 조건부 후보다. 홍콩·미국은 자료가 있으나 현재 사전학습에 포함되어 있어 국가 제외 재학습 설계가 필요하다.

이번 조사는 자료 확보와 적격성의 1차 점검이다. 새 국가 모델의 학습·성능 평가나 최종 포함 결정은 하지 않았다. 실제 점수에 따라 국가를 고르지 않고, 지표 정의·학습량·평가기간·결측·출처 중복을 먼저 확인한다.

## 먼저 바로잡을 사항: 호주 2026년 원자료는 존재한다

기존 `AU/expected_keys.csv`와 `AU/inputs/roles.csv`는 시험을 ISO 2024·2025년으로 정했으므로 2025년 말에 끝난다. 이를 보고 호주 원자료 자체에 2026년이 없다고 설명한 것은 잘못이었다.

보관된 `rerun_1011/data/corpus_raw/who_fluid_epi.csv`에는 호주 전체 연령의 **ISO2026-W01–W40, 40주**에 ILI_CASE와 양수 ILI_OUTPATIENTS가 있다. 주 시작일은 **2025-12-29–2026-09-28**이다. `australia_2026_raw_evidence.csv`에 근거 행을 저장했다. 이전 11월 19일의 `southern_hemisphere/yearly_coverage.csv`에도 이 40주가 기록되어 있었다.

사용자가 요청한 호주 제외 및 3개국 점수는 유지했다. 다만 제외 사유를 “2026년 자료 부재”로 논문에 쓰면 안 된다. `../external_threecountry_20261122/`의 설명과 설정을 정정하고 수정 전 기록은 별도로 보존했다. 호주를 다시 포함할지, 동일 달력 기간 또는 남반구 연도 중 어떤 시험 단위를 사용할지는 후속 설계 문제다.

## 실제로 확보한 후보

### 1. 프랑스: 기존 평가 기간의 주간 ILI 104주 확보

- 공식 제공자: Réseau Sentinelles, INSERM / Sorbonne Université.
- [공식 API 안내](https://www.sentiweb.fr/france/fr/?page=api), [현재 지표 메타데이터](https://www.sentiweb.fr/api/v1/datasets/rest/indicators).
- [다운로드한 국가 전체 ILI CSV](https://www.sentiweb.fr/api/v1/datasets/rest/dataset?id=inc-3-PAY&span=all&$format=csv).
- 선택 계열: `inc-3-PAY`, 역사적 Sentinelles 단독 자료원 `rs`. `rs_iqvia` 합동 자료원과 임의로 섞지 않았다.
- 목표 후보: `inc100`, 인구 10만 명당 임상 ILI 발생률. 검사 양성률이 아니다. 공식 정의는 갑작스러운 39°C 초과 발열, 근육통 및 호흡기 증상이다.
- CSV 2,194행, 유효한 비음수 발생률 2,193주. 최초 1984-10-29, 최신 2026-11-09(2026-W46).
- 현재 북반구 시험 기간 **2024-W36–2026-W35의 104주 모두 유효**하며 주차 중복은 없다.
- 원자료와 해시: `raw/france_ili.csv`, `raw/france_ili.csv.metadata.json`.
- 남은 점검: 튜닝·보정 및 16주 입력/12주 정점 특성의 연속성, 학습 분산, 보고체계 변화, 학습용 스케일러, 국가 제외 조건.
- 기존 사용 이력: 과거 개발·사전학습 목록에 France가 존재한다. 다만 기존 4개국 실행의 2022-01-03 출처 제한 후 `source_audit.json`의 실제 유지 목록에는 없다. 이를 “처음 접하는 국가”라고 쓰지 않고, 각 실행의 실제 입력을 확인한다.
- 판단: **추가 적응 후 홀드아웃의 가장 준비가 쉬운 후보**. 전체 연령 계열이므로 연령층화 검증으로 해석하지 않는다.

### 2. 포르투갈: 2016–2026년 진료 분자·분모 확보

- 공식 제공자: SNS Transparência / ACSS.
- [자료 설명](https://transparencia.sns.gov.pt/explore/assets/atendimentos-nos-csp-gripe/), [공개 표](https://transparencia.sns.gov.pt/explore/assets/atendimentos-nos-csp-gripe/view/?flg=pt).
- [CSV 내보내기](https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets/atendimentos-nos-csp-gripe/exports/csv?lang=en&timezone=UTC&use_labels=false&delimiter=%2C).
- 일별 전체 진료 수 `no_consultas_nos_csp`와 독감/독감양 증후군 진료 수 `no_consultas_gripe_nos_csp`를 제공한다.
- 2016-11-01–2026-11-19, 18,348개 일자–지역 행, 5개 지역. 일자–지역 중복은 없다.
- 시험 후보 **2024-09-02–2026-08-30의 104주 × 7일 × 5지역 = 3,640행이 모두 존재**하며, 해당 분자·분모에 결측·음수·분자 초과가 없다.
- 가능한 주간 지표: `1,000 × (주간·지역별 진료 분자의 합) / (같은 범위 전체 진료 분모의 합)`. 일별 비율의 단순 평균이나 지역 인구 가중평균으로 대체하지 않는다. 일별 자료의 완전성 및 지역 보고범위를 먼저 확정한다.
- [DGS 2023/24 기술 지침](https://www.dgs.pt/em-destaque/plano-de-contingencia-para-a-resposta-sazonal-em-saude-referencial-tecnico-inverno-20232024-pdf.aspx)은 syndrome gripal 진료를 ICPC-2 R80으로 구분한다. 다만 이것이 다운로드한 모든 연도에 동일하게 적용됐는지, 임상 sentinel ILI와 어느 정도 일치하는지 추가 확인해야 한다.
- 별도 병원 응급자료의 “호흡기감염 진단”은 더 넓은 질병군을 포함할 수 있으므로 이번 지표와 합치지 않는다.
- 검사한 과거 개발 목록 및 현재 실행의 유지 국가 목록에 Portugal은 없다. 문서화되지 않은 과거 접근까지 없었다는 증명은 아니다.
- 판단: **신규 외부 국가 후보로 우선순위가 높다.** 원자료 획득 문제는 해결했고, 지표 정의와 주간 집계를 검증한 뒤 최종 포함 여부를 결정한다. 단순히 이미 완성된 sentinel ILI 자료라고 부르지 않는다.

## 다른 유력 후보

| 국가/지역 | 2026년 및 목표 지표 확인 | 기존 사용 이력 | 필요한 작업 / 판단 |
|---|---|---|---|
| 중국 본토 | 공식 CNIC 2026-W46 주보까지 존재. 남부·북부 sentinel 외래/응급 ILI%를 본문 수치로 보고 | 검사한 과거·현재 학습 국가 목록에 본토 라벨 없음 | 주보별 숫자 추출 및 2022–2026 연속성 감사 필요. 남부·북부를 별개 국가로 세지 않고 국가 안의 2개 계열로 평가. 합계 분모 없이 전국 비율로 단순 평균하지 않음 |
| 홍콩 | CHP가 2010–2026 연도별 주간 진료율 표 제공; 2026-W46까지 확인. FMC/PMP 별도, 외래 1,000건당 | 과거 및 현재 출처에 HongKong 포함 | 자료 획득은 쉬움. 신규 미사용 국가 검증은 아니며 국가/지역 제외 재학습 필요. FMC는 2020년 수집 방식 변경을 고려. 중국 본토와 구분하여 감시체계 수를 보고 |
| 미국 | CDC ILINet 2026년 외래 ILI 비율 및 다운로드 제공 | USA 및 CDC HHS 지역들이 과거·현재 출처에 포함 | 미국 전국과 모든 HHS 지역을 함께 제외한 재학습 필요. 주차 및 2021년 사례 정의 변경을 검토. HHS 지역들을 독립 국가 수로 세지 않음 |

중국 본토 자료와 관련하여, 이 저장소의 `database/china_data.csv`와 `flux_china_data.csv`는 **실제로 홍콩 자료**다. `database/README_datasets.md`와 생성 코드에 이 점이 명시되어 있어, 파일명만 보고 본토 데이터를 이미 사용했다고 판단하지 않았다.

공식 근거:

- [CNIC 주보 목록](https://ivdc.chinacdc.cn/cnic/zyzx/lgzb/)
- [CNIC 2026-W44 주보: 외래/응급 ILI% 명시](https://ivdc.chinacdc.cn/cnic/en/Surveillance/WeeklyReport/202611/P020261105830265755524.pdf)
- [홍콩 주간 ILI 연도별 표](https://www.chp.gov.hk/en/static/24015.html)
- [홍콩 2026 수치 표](https://www.chp.gov.hk/en/statistics/data/10/26/44/292/7105.html?f=486)
- [CDC ILINet 다운로드 화면](https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html)
- [CDC 2026-W34 및 사례 정의 변경 주석](https://www.cdc.gov/fluview/surveillance/2026-week-34.html)

## 지금 바로 권하지 않는 후보

- **뉴질랜드**: [PHF Science 2024 연례 보고서](https://www.phfscience.nz/media/gj3bkkvp/2024acuterespiratoryillnesssurveillancereport.pdf)는 HealthStat 증후군 자료가 2024년 중반까지였고 2025년에 부재했다고 명시한다. 2026년 프로그램 재도입 계획만으로 2024–2026 동일 정의의 연속 임상 ILI를 확보했다고 볼 수 없다. FluTracking 자가보고와 GP 진료율도 다른 타깃이다.
- **네덜란드**: [RIVM 2025/26 연례 보고](https://www.rivm.nl/en/respiratory-infections/annual-reporting-surveillance-acute-respiratory-infections-2025-2026-syndromic-surveillance)는 Nivel ILI 보고가 2026-W09부터 중단됐다고 명시한다. 현 시험 종료인 W35까지 같은 지표를 요구하면 부적합하다.
- **캐나다**: 현재 [FluWatch+ 공개 화면](https://health-infobase.canada.ca/respiratory-virus-surveillance/index.html?wbdisable=true)에서 확인한 증후군 수치는 FluWatchers의 자발적 발열·기침 보고 비율이다. 이를 외래 진료 ILI로 대체할 수 없다. 2026년까지의 sentinel 진료율 원자료가 별도로 연속 제공되는지 추가 확인 전에는 우선 후보로 확정하지 않는다.
- **WHO 원자료만 이용하는 기타 국가**: `who_coverage.csv`는 전체 연령 ILI 분자와 외래/인구 분모가 함께 있는 주를 보수적으로 센 결과다. 여러 국가가 2026년 일부 주만 갖는다. 이는 각 국가기관의 전체 가용성이나 다른 제공 지표가 없다는 뜻이 아니다. 결측 주를 0으로 채우거나 연도별 다른 분모를 이어붙여 완전한 시험을 만들지 않는다.

## 권장 다음 단계

1. 프랑스와 포르투갈의 정의·학습/튜닝/보정·입력 이력 창을 먼저 감사한다. 프랑스의 공식 ILI 지표를 유지하고, 포르투갈의 R80 기반 분자 정의와 적용 기간을 확정한다.
2. 추가할 국가 집합과 국가별 평가 단위를 성능 확인 전에 고정한다. 해당 국가를 공통 사전학습과 혼합학습에서 제외하고 지역별 별칭도 점검한다. 현재 출처에 없는 후보를 추가하더라도 기존 모델을 그대로 쓸 수 있는지는 실제 입력 해시로 확인한다.
3. 동일한 PP-Former·DLinear·PatchTST 20멤버와 GBM-AT·지속성·계절 지속성으로 평가한다. 국가별 원 단위와 sMAE, 보정 전후, 신뢰구간 및 제외 민감도를 모두 보고한다.
4. 국가 동등 평균은 국가 수에 따라 1/N으로 바꾼다. 프랑스의 지역이나 중국 남·북부를 독립 국가로 늘려 평균 가중치를 왜곡하지 않는다.

현재 확정된 점수는 이전 3개국 재집계뿐이다. 이 조사 결과에 새 국가의 성능 수치는 없다.

## 저장 근거

- `raw/`: 공식 CSV/HTML과 URL·해시 기록.
- `download_coverage.json`: 프랑스와 포르투갈의 실제 다운로드 범위·시험기간 완전성.
- `who_coverage.csv`: 로컬 WHO 스냅샷의 2026년 ILI 분자·분모 가용성.
- `australia_2026_raw_evidence.csv`: 호주 2026년 40주 근거.
- 기존 학습 포함 감사: `../external_multicountry_20261119/audit/source_audit.json`, 현재 실행 출처 감사: `../external_multicountry_20261119/run_four_20261119/source_audit.json`.
