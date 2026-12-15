"""Origin-aware Korean inputs; fixed maximum lag controls common eligibility."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import dataset as D
from protocol import _lag_map

ALL_FEATURES = list(D.FEATURES)
WEATHER = ['avg_temp', 'temp_range', 'avg_temp_lag1', 'avg_temp_lag2']


def features_for(scenario):
    return [f for f in ALL_FEATURES if scenario[0] != 'D' or f not in WEATHER]


def aggregate_weather(daily, dates):
    daily = daily.copy()
    daily['date'] = pd.to_datetime(daily.date)
    daily = daily.set_index('date')
    assert daily.index.is_unique
    rows = []
    for date in pd.to_datetime(dates):
        row = dict(date=date)
        for prefix, days in [('full', 7), ('partial', 3)]:
            z = daily.reindex(pd.date_range(date, periods=days))
            count = int(z[['min_temp', 'max_temp']].notna().all(axis=1).sum())
            lo, hi = (z.min_temp.min(), z.max_temp.max()) if count == days else (np.nan, np.nan)
            row.update({f'{prefix}_min': lo, f'{prefix}_max': hi,
                        f'{prefix}_mid': (lo+hi)/2, f'{prefix}_range': hi-lo,
                        f'{prefix}_days': count})
        rows.append(row)
    return pd.DataFrame(rows)


class AvailabilityFold(D.FoldData):
    def __init__(self, fold, age_group, scenario, seq_len=16, **kwargs):
        self.scenario = scenario
        super().__init__(fold, age_group, seq_len=seq_len, features=features_for(scenario),
                         lag_map=_lag_map(1, int(scenario[1]), int(scenario[0] == 'B')))
        self.max_lag = 2  # Identical training and scoring calendars in all eight arms.
        if scenario[0] == 'C':
            self.partial = self.df[['partial_mid', 'partial_range']].to_numpy(float)
        origins = self.training_origins('train')
        if not len(origins):
            raise ValueError(f'No training windows: {fold.fold_id}/{age_group}')
        raw = self.raw_window_at(origins)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            med = np.nanmedian(raw.reshape(-1, len(self.features)), axis=0)
        self.feat_median = np.where(np.isfinite(med), med, 0.)
        self.training_weather_missing = int(np.isnan(raw).sum())

    def training_origins(self, split):
        pool = set(self._pool(split).tolist())
        return np.asarray([t for t in range(self.L-1+self.max_lag, len(self.y)-self.H)
            if self._span_ok(t) and all(j in pool and self.valid[j]
                                       for j in range(t+1, t+self.H+1))], dtype=int)

    def raw_window_at(self, origins):
        if not len(origins):
            return np.empty((0, self.L, len(self.features)))
        x = np.stack([self.X[t-self.L+1:t+1].copy() for t in origins])
        if self.scenario[0] == 'C':
            x[:, -1, self.features.index('avg_temp')] = self.partial[origins, 0]
            x[:, -1, self.features.index('temp_range')] = self.partial[origins, 1]
        return x

    def window_at(self, origins):
        x = self.raw_window_at(origins)
        return np.where(np.isfinite(x), x, self.feat_median[None, None, :])

    def windows(self, split, multi_horizon=True):
        if not multi_horizon:
            raise ValueError('Use test_targets for individual horizons')
        origins = self.training_origins(split)
        y = np.stack([self.y[t+1:t+self.H+1] for t in origins]) if len(origins) else np.empty((0, self.H))
        return origins, self.window_at(origins), y

    def test_targets(self, h, split='test'):
        # Legacy bridge additionally predicts the 28 historical boundary keys.
        # These never enter the main eight-condition cohort or training windows.
        if self.scenario == 'L1' and split == 'test':
            self.max_lag = 1
            try:
                return super().test_targets(h, split)
            finally:
                self.max_lag = 2
        return super().test_targets(h, split)


def set_panel(path):
    D.PANEL = Path(path)
    D._panel_cache = None


def key_rows(fold, fd):
    rows = []
    for split in ('val', 'cal', 'test'):
        for h in range(1,5):
            origins, targets = fd.test_targets(h, split)
            for t, j in zip(origins, targets):
                origin = pd.Timestamp(fd.dates[t])
                rows.append(dict(fold=fold.fold_id, split=split, age_group=fd.age,
                    horizon=h, date=str(pd.Timestamp(fd.dates[j]).date()), origin=str(origin.date()),
                    issue_at=(origin + pd.Timedelta(days=3,hours=18)).tz_localize('Asia/Seoul').isoformat(),
                    y_true=float(fd.y[j]), sd=float(np.std(fd.y_train))+1e-8,
                    high_threshold=fd.high_threshold))
    return rows
