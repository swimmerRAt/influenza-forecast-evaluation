"""예측 프로토콜 정의 — 사후적합(hindcast) vs 실시간(operational real-time).

리뷰 지적 §3: "contemporaneous detection rate를 쓰면서 실시간 예측을 주장할 수 없다."

해결 방식 — **피처를 빼는 대신 발표 지연만큼 시프트한다.**
  원점 t에서 예측할 때 각 변수는 `lag_map[f]` 주 전의 값만 사용한다.
  피처 차원이 유지되므로 프로토콜 간 비교가 모델 용량 변화와 교란되지 않는다.
  (기존 reporting_delay.py는 피처를 제거했기 때문에 '지연 효과'와 '정보량 감소 효과'가
   섞여 있었다. 시프트 방식은 두 효과를 분리한다.)

실제 발표 지연 (KDCA 감염병 표본감시 주간소식지 기준)
  ILI(외래환자 1,000명당 의사환자분율) : 해당 주 종료 후 익주 발표 → **1주 지연**
  호흡기 바이러스 검출률(detection_rate) : 검체 검사 소요로 ILI보다 **1주 더 지연**
  기상(기온) : 사실상 실시간 → **지연 0**
  달력 피처(week_sin/cos) : 지연 없음

프로토콜
  P0_hindcast  : 전 변수 지연 0. 원고의 기존 설정. **상한 성능(upper bound)** 으로만 보고.
  P1_realtime  : ILI 1주, detection_rate 2주 지연. **논문의 주 결과.**
  P2_optimistic: ILI 1주, detection_rate 1주 지연 (검사 지연이 없다고 가정한 낙관 시나리오).

주의 — 호라이즌의 의미가 바뀐다.
  P1에서 h=1은 "마지막 관측 ILI(t-1) 기준 2주 앞"이다.
  P0의 h와 직접 비교하면 안 되며, 논문 표에 반드시 명시한다.
"""

from dataset import FEATURES

# 파생 lag 피처는 원변수 지연만큼 추가로 밀린다 (ili_lag1 = ili(t-1) → 지연 d면 ili(t-1-d))
_ILI_FAMILY = ["ili", "delta_ili", "days_since_peak", "ili_lag1", "ili_lag2", "ili_lag3"]
_DR_FAMILY = ["detection_rate", "detection_rate_lag1", "detection_rate_lag2"]


def _lag_map(ili_delay: int, dr_delay: int, temp_delay: int = 0) -> dict:
    m = {}
    for c in _ILI_FAMILY:
        if ili_delay:
            m[c] = ili_delay
    for c in _DR_FAMILY:
        if dr_delay:
            m[c] = dr_delay
    for c in ["avg_temp", "temp_range", "avg_temp_lag1", "avg_temp_lag2"]:
        if temp_delay:
            m[c] = temp_delay
    return {k: v for k, v in m.items() if k in FEATURES}


PROTOCOLS = {
    "P0_hindcast":   dict(ili=0, dr=0, desc="전 변수 동시점 (기존 원고 설정; 상한 성능)"),
    # D19 (2026-09-21): KDCA 주간소식지는 ILI와 바이러스 검출률을 **같은 호에** 싣는다.
    #   검출률이 ILI보다 한 주 더 늦다는 애초 가정은 실제 공개 패턴과 맞지 않았다.
    #   따라서 주 프로토콜을 P1b로 바꾸고, 기존 P1은 보수적 민감도 분석으로 남긴다.
    "P1b_realtime":  dict(ili=1, dr=1, desc="ILI 1주·검출률 1주 지연 (실제 공개 패턴; 주 결과)"),
    "P1_realtime":   dict(ili=1, dr=2, desc="ILI 1주·검출률 2주 지연 (보수적 민감도)"),
    # 과거 이름 — P1b와 지연이 같다. 새 실행에는 쓰지 말 것 (파일 계보 혼동 방지).
    "P2_optimistic": dict(ili=1, dr=1, desc="P1b의 옛 이름 (사용 중단)"),
}

PRIMARY = "P1b_realtime"


def lag_map_of(name: str) -> dict:
    p = PROTOCOLS[name]
    return _lag_map(p["ili"], p["dr"])


def describe():
    for k, v in PROTOCOLS.items():
        lm = lag_map_of(k)
        print(f"{k:14s} ili={v['ili']}w dr={v['dr']}w  shifted={len(lm)}개 피처  — {v['desc']}")
        if lm:
            print("               " + ", ".join(f"{c}(+{d})" for c, d in lm.items()))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    describe()
