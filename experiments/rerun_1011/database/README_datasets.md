# database/ 데이터셋 안내

## 다국가 ILI 통합 데이터셋

### `multicountry_ili_weekly.csv` ★ 주 데이터셋
10개국 44개 시계열, 12,016행, 주간.

| 컬럼 | 설명 |
|---|---|
| `region_id` | 시계열 식별자 `국가\|연령군` |
| `country` | Korea, USA, HongKong, Belgium, Czechia, Denmark, Estonia, Ireland, Netherlands, Poland |
| `age_group` | 국가별 연령 구분 + **`total`(전 국가 보유)** |
| `date` | 해당 ISO 주의 **월요일** |
| `iso_year`, `iso_week`, `season` | 절기 = ISO 27주 ~ 다음해 26주 |
| `ili` | ILI 지표 **(원값, 국가마다 단위 다름 — 아래 주의)** |
| `detection_rate` | 인플루엔자 검출 양성률 |

**국가 단위 분석은 이렇게:**
```python
df = pd.read_csv("database/multicountry_ili_weekly.csv", parse_dates=["date"])
national = df[df.age_group == "total"]      # 10개국 × 3,578행
```

**연령별 분석은 이렇게:**
```python
by_age = df[df.age_group != "total"]        # Korea 6구간, 유럽 4구간
```

#### ⚠️ ILI 단위가 국가마다 다릅니다

| 국가 | 단위 | ILI 중앙값 |
|---|---|---|
| Korea | 천명당 | 7.6 |
| USA | ILINet % | 5.6 |
| HongKong | (자체 지표) | 36.4 |
| 유럽 7개국 | 10만명당 | 6.6 ~ 287.2 |

**최대 3자리수 차이.** 국가 간 학습·비교 시 반드시 **국가별 정규화** 후 사용할 것.

#### `total` 산출 방식

| 국가 | 방식 |
|---|---|
| 유럽 7개국, USA, HongKong | 원자료가 제공하는 공식 total |
| **Korea** | **인구 가중평균으로 산출** |

한국만 연령별 자료뿐이라 다음과 같이 집계했습니다:

```
ILI_total[t] = Σ_a ( ILI_a[t] × pop_a ) / Σ_a pop_a
```

ILI가 인구당 비율이므로 인구 가중평균이 올바른 집계입니다. 단순평균은 인구가 적은
소아 연령군(ILI가 높음)을 과대반영합니다 — 한국 기준 단순평균은 total보다 4% 높습니다.

**집계법 검증**: 유럽 7개국은 연령군과 공식 total을 모두 제공하므로 대조가 가능했습니다.

| 방식 | 공식 total과의 상관 | 비율 (집계/공식) |
|---|---|---|
| **인구 가중평균** | **0.995** | **0.996** |
| 단순평균 | 0.964 | 1.443 |

인구가중은 공식 집계를 거의 정확히 재현하고, 단순평균은 최대 1.94배까지 틀립니다.
→ 한국 total도 신뢰할 수 있습니다.

---

### `population_weights.csv`
UN WPP 2024 기반 연령군별 인구·가중치 (10개국 × 2000~2023년, 1,248행).

| 컬럼 | 설명 |
|---|---|
| `country`, `year`, `age_group` | |
| `population` | 명 |
| `weight` | 해당 국가·연도 내 연령군 비중 (합=1) |

한국 2023 가중치: 0-6 **0.040** / 7-12 **0.052** / 13-18 **0.053** / 19-49 **0.424** / 50-64 **0.248** / 65+ **0.183**
(총인구 5,175만명 — 통계청 발표치와 일치)

**연도별 가중치**를 사용해 인구구조 변화를 반영합니다. WPP는 2023년까지 제공되므로
2024년 이후는 2023 가중치를 유지합니다.

---

### `europe_data.csv`
ECDC ERVISS 원본 정리본. 유럽 23개국 연령별 주간 ILI, 19,208행.
`multicountry_ili_weekly.csv`는 이 중 품질 기준을 통과한 7개국만 포함합니다.

⚠️ 기간이 **2022-W25부터**라 한국 test 절기와 달력이 겹칩니다. 전이학습 소스로 쓸 때
"동시기 타국 정보를 사용했다"는 점을 Methods에 명시해야 합니다.

⚠️ Finland·Luxembourg·Malta는 ILI 단위가 다릅니다(`ili_unit` 컬럼 참조).

---

## 재생성 순서

```bash
# 1) 유럽 원자료 정리  (ECDC 저장소 필요)
git clone --depth 1 https://github.com/EU-ECDC/Respiratory_viruses_weekly_data.git /tmp/ecdc
python database/build_europe_dataset.py --src /tmp/ecdc

# 2) 인구 가중치 캐시  (UN WPP 62MB 필요, 최초 1회)
#    https://population.un.org/wpp/ → WPP2024_PopulationBySingleAgeSex_Medium_1950-2023.csv.gz
python database/build_population_weights.py --wpp <경로>/wpp.csv.gz

# 3) 통합 데이터셋  (위 두 산출물만 있으면 됨, WPP 원본 불필요)
python database/build_multicountry_dataset.py
```

---

## 기타 원자료

| 파일 | 내용 |
|---|---|
| `china_data.csv` | **실제로는 홍콩 자료** (파일명은 호환 위해 유지). 주간 643행 |
| `japan_data.csv` | 일본, 540행. **미사용** — ILI 단위 불명(값 3800대), 검출률 결측 |
| `china_weather.csv`, `flux_china_data.csv` | 홍콩 보조 자료 |
