"""시즌 단위 Rolling-Origin 백테스트 분할 (설계서 §3.1).

두 가지 분할 모드
  make_folds()             기존 3분할: train / val(모델선택+보정 겸용) / test
  make_folds(nested=True)  4분할: train / tune(모델선택) / cal(보정 전용) / test

리뷰 지적 §4: 검증셋을 조기종료·하이퍼파라미터 선택과 conformal 보정에 이중 사용하면
conformal의 유한표본 커버리지 보장이 성립하지 않는다. nested 모드는 보정 전용 시즌을
따로 떼어 이 문제를 제거한다. 대신 학습 시즌이 하나 줄고, 시즌이 부족한 F1은 탈락한다
(F1은 학습창이 30개뿐이라는 별도 지적 C4와도 맞물린다).
"""
from dataclasses import dataclass, field
from typing import List, Optional

# 평가 가능한 시즌 (실제 피크 보유). 2021은 COVID 마스킹 직후 10주 잔여분이라 학습에만 사용.
TEST_SEASONS = [2019, 2022, 2023, 2024, 2025]
TRAIN_ONLY_SEASONS = [2021]
ALL_SEASONS = [2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]
EVALUABLE = set(TEST_SEASONS) | {2017, 2018}


@dataclass
class Fold:
    fold_id: str
    test_season: int
    val_season: int
    train_seasons: List[int] = field(default_factory=list)
    cal_season: Optional[int] = None      # nested 모드에서만 채워짐 (보정 전용)

    def __repr__(self):
        c = f" cal=[{self.cal_season}]" if self.cal_season is not None else ""
        return (f"{self.fold_id}: train={self.train_seasons} "
                f"val=[{self.val_season}]{c} test=[{self.test_season}]")


def make_folds(nested: bool = False) -> List[Fold]:
    """확장창(expanding window). val은 항상 test 직전의 평가 가능 시즌.
    nested=True면 그 직전 평가 가능 시즌을 보정 전용(cal)으로 추가 분리한다."""
    folds = []
    for i, ts in enumerate(TEST_SEASONS):
        prior = [s for s in ALL_SEASONS if s < ts]
        # val = test 직전의 '평가 가능' 시즌 (train-only 시즌은 val로 쓰지 않음)
        val_candidates = [s for s in prior if s in EVALUABLE]
        if not val_candidates:
            continue
        val = val_candidates[-1]
        cal = None
        if nested:
            cal_candidates = [s for s in val_candidates if s != val]
            if not cal_candidates:
                continue                       # 보정 시즌을 뗄 수 없는 폴드는 탈락
            cal = cal_candidates[-1]
        train = [s for s in prior if s != val and s != cal]
        if not train:
            continue
        folds.append(Fold(f"F{i+1}", ts, val, train, cal))
    return folds


if __name__ == "__main__":
    print("--- 기존 3분할")
    for f in make_folds():
        print(" ", f)
    print("--- nested 4분할 (보정 전용 시즌 분리)")
    for f in make_folds(nested=True):
        print(" ", f)
