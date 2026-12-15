"""폴드별 데이터 접근 + 윈도우 생성 (누수 차단 + 발표 지연 프로토콜)."""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
PANEL = BASE / "data" / "panel" / "kr_weekly_panel.csv"

FEATURES = [
    "ili", "delta_ili", "detection_rate", "avg_temp", "temp_range",
    "week_sin", "week_cos", "days_since_peak",
    "ili_lag1", "ili_lag2", "ili_lag3",
    "avg_temp_lag1", "avg_temp_lag2",
    "detection_rate_lag1", "detection_rate_lag2",
]
TARGET = "ili"
AGE_GROUPS = ["<1", "1-6", "7-12", "13-18", "19-49", "50-64", "65+"]  # KDCA 연령 7군 원값 (1012 재실행)
MAX_H = 4


_panel_cache = None
def load_panel() -> pd.DataFrame:
    global _panel_cache
    if _panel_cache is None:
        d = pd.read_csv(PANEL, parse_dates=["date"])
        _panel_cache = d
    return _panel_cache.copy()


class FoldData:
    """한 (fold, age_group)에 대한 학습/검증/보정/테스트 뷰.

    시계열 전체를 하나의 배열로 유지하고 season 라벨로 역할을 나눈다.
    윈도우는 '입력 구간 전체 + 타깃이 모두 valid'일 때만 생성 → COVID 공백을 자동 회피.

    lag_map: {피처명: 발표 지연(주)}. 원점 t의 입력 벡터에서 해당 피처를 t-지연 값으로 바꾼다
             (protocol.py 참조). 지연을 반영하면 입력창이 그만큼 과거로 확장되므로
             유효성 검사 구간도 함께 늘린다.
    """

    def __init__(self, fold, age_group: str, seq_len: int = 16, max_h: int = MAX_H,
                 features=None, lag_map=None):
        self.fold, self.age, self.L, self.H = fold, age_group, seq_len, max_h
        self.features = list(features) if features else list(FEATURES)
        self.lag_map = {k: int(v) for k, v in (lag_map or {}).items() if k in self.features}
        self.max_lag = max(self.lag_map.values(), default=0)
        d = load_panel()
        d = d[d.age_group == age_group].sort_values("date").reset_index(drop=True)
        self.df = d
        self.y = d[TARGET].to_numpy(float)
        self.X = self._apply_lags(d[self.features].to_numpy(float))
        self.valid = d["valid"].to_numpy(bool)
        self.season = d["season"].to_numpy(int)
        self.dates = d["date"].to_numpy()
        self.iso_week = d["iso_week"].to_numpy(int)

        self.tr_seasons = set(fold.train_seasons)
        self.va_season, self.te_season = fold.val_season, fold.test_season
        self.cal_season = getattr(fold, "cal_season", None)

        # 학습 구간 인덱스 (스케일러·임계값 산출용)
        self.tr_idx = np.where(np.isin(self.season, list(self.tr_seasons)) & self.valid)[0]
        self.va_idx = np.where((self.season == self.va_season) & self.valid)[0]
        self.te_idx = np.where((self.season == self.te_season) & self.valid)[0]
        self.cal_idx = (np.where((self.season == self.cal_season) & self.valid)[0]
                        if self.cal_season is not None else np.array([], dtype=int))

        self.y_train = self.y[self.tr_idx]
        # 고정 임계값 (학습 구간 기준) — 설계서 §4.2
        self.high_threshold  = float(np.nanquantile(self.y_train, 0.90))
        self.alarm_threshold = float(np.nanquantile(self.y_train, 0.75))

        # 피처 결측 보정: 학습 구간 중앙값 (fold 내부에서만 산출)
        self.feat_median = np.nanmedian(self.X[self.tr_idx], axis=0)
        self.feat_median = np.where(np.isfinite(self.feat_median), self.feat_median, 0.0)

    # ------------------------------------------------------------ 발표 지연
    def _apply_lags(self, X: np.ndarray) -> np.ndarray:
        """피처별 발표 지연 시프트. 패널은 연령군별 연속 주간 격자이므로 index shift = week shift."""
        if not self.lag_map:
            return X
        X = X.copy()
        for c, k in self.lag_map.items():
            j = self.features.index(c)
            col = X[:, j].copy()
            X[k:, j] = col[:-k]
            X[:k, j] = np.nan
        return X

    def _span_ok(self, t: int) -> bool:
        """원점 t의 입력창(지연 포함)이 전부 valid인가."""
        s = t - self.L + 1 - self.max_lag
        return s >= 0 and bool(self.valid[s: t + 1].all())

    # ---------------------------------------------------------------- 윈도우
    def _origins_for(self, idx_pool: np.ndarray, h: int) -> np.ndarray:
        """타깃 τ가 idx_pool에 속하는 origin t=τ-h 목록. 입력창 전체 valid 요구."""
        out = []
        for tau in idx_pool:
            t = tau - h
            if t < 0 or not self._span_ok(t):
                continue
            if not self.valid[tau]:
                continue
            out.append(t)
        return np.array(out, dtype=int)

    def _pool(self, split: str) -> np.ndarray:
        return {"train": self.tr_idx, "val": self.va_idx,
                "cal": self.cal_idx, "test": self.te_idx}[split]

    def windows(self, split: str, multi_horizon: bool = True):
        """(origins, X_win, Y) 반환.
        multi_horizon=True → Y shape (N, H): origin t에서 t+1..t+H 동시 예측용.
        학습/검증은 multi-horizon, 테스트 평가는 horizon별로 분리 사용."""
        pool = self._pool(split)
        pool_set = set(pool.tolist())
        origins = []
        for t in range(self.L - 1 + self.max_lag, len(self.y) - self.H):
            if not self._span_ok(t):
                continue
            tgt = [t + h for h in range(1, self.H + 1)]
            if not all(j < len(self.y) and self.valid[j] for j in tgt):
                continue
            # 타깃 H개가 '전부' 해당 split에 속할 때만 채택.
            # any() 로 두면 학습 창이 val 타깃을, val 창이 test 타깃을 포함하여
            # 모델선택·조기종료에 미래 정보가 새어든다 (누수).
            if not all(j in pool_set for j in tgt):
                continue
            origins.append(t)
        origins = np.array(origins, dtype=int)
        if len(origins) == 0:
            return origins, np.empty((0, self.L, len(self.features))), np.empty((0, self.H))
        Xw = np.stack([self.X[t - self.L + 1: t + 1] for t in origins])
        Xw = np.where(np.isfinite(Xw), Xw, self.feat_median[None, None, :])
        Yw = np.stack([self.y[t + 1: t + 1 + self.H] for t in origins])
        return origins, Xw, Yw

    def test_targets(self, h: int, split: str = "test"):
        """호라이즌 h에 대한 (origin, target_idx) 목록."""
        t_list = self._origins_for(self._pool(split), h)
        return t_list, t_list + h

    def window_at(self, t_list: np.ndarray) -> np.ndarray:
        """원점 목록 → (N, L, F) 입력창 (결측은 학습 중앙값 대체)."""
        Xw = np.stack([self.X[t - self.L + 1: t + 1] for t in t_list])
        return np.where(np.isfinite(Xw), Xw, self.feat_median[None, None, :])


def describe(lag_map=None):
    from splits import make_folds
    d = load_panel()
    print(f"패널: {len(d)} rows, {d.age_group.nunique()} 연령군")
    for f in make_folds():
        fd = FoldData(f, "19-49", seq_len=16, lag_map=lag_map)
        tr, _, _ = fd.windows("train"); va, _, _ = fd.windows("val"); te, _, _ = fd.windows("test")
        print(f"  {f.fold_id}  train_win={len(tr):3d}  val_win={len(va):3d}  test_win={len(te):3d}  "
              f"high_thr={fd.high_threshold:.1f}  alarm_thr={fd.alarm_threshold:.1f}")


if __name__ == "__main__":
    import sys; sys.path.insert(0, str(Path(__file__).parent))
    import protocol as P
    for name in ["P0_hindcast", "P1_realtime"]:
        print(f"--- {name}")
        describe(P.lag_map_of(name))
