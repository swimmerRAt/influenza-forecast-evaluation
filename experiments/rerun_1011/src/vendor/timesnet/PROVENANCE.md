# TimesNet — 저자 공개 구현 출처

- 논문: Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis," ICLR 2023.
- 코드: https://github.com/thuml/Time-Series-Library (저자 연구실 THUML의 공식 저장소).
  `https://github.com/thuml/TimesNet` 는 README·그림만 있는 안내용 저장소이고
  구현은 Time-Series-Library 를 가리킨다.
- 내려받은 시점: 2026-09-23, 커밋 `4e938a1767106324dd753b2a44832bf870a0252e` (2026-04-18).

## 가져온 파일 (원본 그대로, 한 글자도 고치지 않음)
- `models/TimesNet.py`
- `layers/Embed.py`
- `layers/Conv_Blocks.py`
- `models/__init__.py`, `layers/__init__.py` 는 빈 파일로 새로 만들었다 (패키지 인식용).

## 저자 기본값 중 우리가 그대로 쓴 것
`scripts/long_term_forecast/ILI_script/TimesNet.sh` 기준.
- `e_layers = 2`, `top_k = 5`, `num_kernels = 6`, `embed = 'timeF'`
- 태스크 분기: `task_name = 'short_term_forecast'` (예측 길이 4주. 분기 내용은
  `long_term_forecast` 와 동일하다)

## 우리가 바꾼 것과 이유
- `seq_len = 16`, `pred_len = 4` — 우리 과제 정의(16주 창, 1~4주 예측).
- `enc_in = c_out = 15` — 우리 입력 채널 수. TSLib의 MS(다변량→단변량) 설정과 같이
  출력 채널을 입력과 같게 두고 ILI 채널만 꺼낸다.
- `freq = 'w'` — 주간 자료.
- `x_mark_enc = None` — 달력 정보는 `week_sin`·`week_cos` 채널로 이미 들어간다.
  저자 코드가 `x_mark is None` 을 이미 지원한다 (`layers/Embed.py` DataEmbedding).
- `d_model = d_ff` 를 64 또는 128 로 두고 **검증 시즌**에서 폴드별로 고른다.
  저자 ILI 스크립트 값 768은 돌리지 않았다: 우리 설정에서 파라미터가 6.75억 개로
  학습 창 약 2천 개를 크게 웃돌고, 1회 학습에 109분이라 폴드 4 × 시드 5 × 용량을
  감당할 수 없다.

## 환경 때문에 고친 것
- 없음.
