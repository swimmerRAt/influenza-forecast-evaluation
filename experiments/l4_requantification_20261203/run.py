"""Rerun only L4 from saved predictions; preserve all earlier experiment outputs."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'selection_calibration_controls_20261203'
sys.path.insert(0, str(SOURCE))
import analyze as A

MODES = ['local', 'pooled_exclude_test', 'pooled']
LABELS = ['폴드별 보정', '통합 보정(평가 시즌 제외)', '통합 보정']


def table(summary, version):
    g = summary[summary.version.eq(version)].set_index('mode').loc[MODES]
    lines = ['| 지표 | ' + ' | '.join(LABELS) + ' |', '|---|---:|---:|---:|']
    for label, col in [('재현율', 'recall_macro'), ('평균 FPR', 'fpr_macro'),
                       ('FPR 표본 표준편차', 'fpr_sd')]:
        lines.append('| ' + label + ' | ' + ' | '.join(f'{v:.6f}' for v in g[col]) + ' |')
    lines.append('| FPR 범위 | ' + ' | '.join(f'{r.fpr_min:.6f}–{r.fpr_max:.6f}' for r in g.itertuples()) + ' |')
    lines.append('| 오경보 비율 FP/(TP+FP) | ' + ' | '.join(f'{v:.6f}' for v in g.false_alarm_ratio_macro) + ' |')
    return '\n'.join(lines)


def main():
    A.HERE = HERE  # Redirect only new L4 exports, never old results or selections.
    for p in [Path(__file__), SOURCE/'analyze.py', A.R.HERE/'run.py',
              A.R.SOURCE/'source/dataset.py', A.R.SOURCE/'source/splits.py',
              A.R.SOURCE/'inputs/kr_weekly_panel.csv',
              ROOT/'rerun_1011/src/final_alarm_perfold_1102.py']:
        A.track(p)
    expected = A.read(A.R.SOURCE/'summary/fixed_test_keys.csv').sort_values(A.KEY).reset_index(drop=True)
    denoms, q75, folds = {}, {}, []
    for fold in A.FOLDS:
        folds.append(dict(fold=fold.fold_id, test_season=fold.test_season,
                          calibration_season=fold.cal_season))
        for age in A.T.AGE_GROUPS:
            fd = A.T.FoldData(fold, age, seq_len=16,
                             lag_map=A.T.TrainConfig(protocol='P1b_realtime').lag_map)
            denoms[fold.fold_id, age] = float(np.std(fd.y_train)) + 1e-8
            q75[fold.fold_id, age] = fd.alarm_threshold
    legacy, raw = A.legacy_ensemble()
    replay = A.read(SOURCE/'latest_pp_replayed_predictions.csv')
    checks = json.loads(A.track(SOURCE/'replay_checks.json').read_text())
    assert checks['passed'] and not checks['new_training']
    for name, digest in checks['inputs'].items():
        assert A.R.sha(A.track(ROOT/name)) == digest, name
    prior_manifest = json.loads((SOURCE/'input_manifest.json').read_text())
    replay_name = str((SOURCE/'latest_pp_replayed_predictions.csv').relative_to(ROOT))
    assert A.R.sha(SOURCE/'latest_pp_replayed_predictions.csv') == prior_manifest[replay_name]
    A.track(SOURCE/'input_manifest.json')
    reference = A.read(A.R.HERE/'models/PP-Former/test_predictions.csv')
    reference = A.R.sorted_frame(reference[reference['mode'].eq('local')])
    actual = A.check_reference(replay[replay.split.eq('test')], expected, reference)
    np.testing.assert_allclose(actual.y_pred, reference.y_pred, atol=1e-3, rtol=0)
    versions = dict(historical_mixed69_40_alarm=A.old_alarm(raw),
                    latest69_tableV_point=replay,
                    legacy69_alarm=legacy[legacy.condition.eq('weight_hi_L0.4')].drop(columns='condition'))
    summary = A.l4(versions, expected, denoms, q75)
    # Independently reconstruct confusion counts from saved pointwise decisions.
    decisions = pd.read_csv(HERE/'l4_decisions.csv')
    seasons = pd.read_csv(HERE/'l4_season_metrics.csv')
    audit = pd.read_csv(HERE/'l4_calibration_audit.csv')
    for (version, mode), d in decisions.groupby(['version', 'mode']):
        assert len(d) == 4690
        assert not d.duplicated(A.KEY).any()
        ref = decisions[(decisions.version == version) & (decisions['mode'] == 'local')]
        pd.testing.assert_frame_equal(d[A.KEY+['y_true', 'y_pred', 'q75']].reset_index(drop=True),
                                      ref[A.KEY+['y_true', 'y_pred', 'q75']].reset_index(drop=True))
        assert np.array_equal(d.event, d.y_true >= d.q75)
        assert np.array_equal(d.alarm, d.y_pred >= d.threshold)
        for fold, g in d.groupby('fold'):
            r = seasons[(seasons.version == version) & (seasons['mode'] == mode) & (seasons.fold == fold)].iloc[0]
            counts = [int((g.event & g.alarm).sum()), int((~g.event & g.alarm).sum()),
                      int((g.event & ~g.alarm).sum()), int((~g.event & ~g.alarm).sum())]
            assert counts == list(r[['tp', 'fp', 'fn', 'tn']])
            tp, fp, fn, tn = counts
            np.testing.assert_allclose([r.recall, r.fpr, r.false_alarm_ratio],
                                       [tp/(tp+fn), fp/(fp+tn), fp/(tp+fp)], atol=1e-14, rtol=0)
    assert not audit[audit['mode'].eq('pooled_exclude_test')].target_season_present.any()
    for r in audit.itertuples():
        donor_seasons = list(map(int, r.donor_seasons.split('|')))
        target = A.FMAP[r.fold].test_season
        assert r.target_season_present == (target in donor_seasons)
        if r.mode == 'pooled_exclude_test':
            assert donor_seasons == [f.cal_season for f in A.FOLDS if f.cal_season != target]
    # The last two target seasons were never in the pooled calibration set.
    for version in versions:
        s = seasons[(seasons.version == version) & seasons.fold.isin(['F4', 'F5'])]
        p = s[s['mode'].eq('pooled')].sort_values('fold')
        e = s[s['mode'].eq('pooled_exclude_test')].sort_values('fold')
        np.testing.assert_array_equal(p[['multiplier', 'tp', 'fp', 'fn', 'tn']],
                                      e[['multiplier', 'tp', 'fp', 'fn', 'tn']])
    # Verify the previous control analysis, without using its scores to fit thresholds.
    old = A.read(SOURCE/'l4_summary.csv').sort_values(['version', 'mode']).reset_index(drop=True)
    pd.testing.assert_frame_equal(summary.sort_values(['version', 'mode']).reset_index(drop=True), old,
                                  check_exact=False, atol=1e-12, rtol=0)
    changes = []
    for version, g in summary.groupby('version'):
        g = g.set_index('mode')
        for start, end in [('local', 'pooled_exclude_test'), ('pooled_exclude_test', 'pooled'), ('local', 'pooled')]:
            changes.append(dict(version=version, start=start, end=end,
                **{f'delta_{c}': float(g.loc[end, c]-g.loc[start, c])
                   for c in ['recall_macro', 'fpr_macro', 'fpr_sd', 'fpr_range']}))
    pd.DataFrame(changes).to_csv(HERE/'l4_contrasts.csv', index=False)
    pd.DataFrame(folds).to_csv(HERE/'fold_seasons.csv', index=False)
    report = '''# L4 재정량화 결과 — 2026-12-03

기존 예측값으로 보정 임계값을 다시 계산했다. 새 학습·후보 선택은 수행하지 않았다. 3가지 모델 버전 각각에 대해 동일한 4,690개 평가점을 고정했다. 기존 결과 및 선택 파일은 수정하지 않았다. 기존 저장 대조분석과 이번 독립 실행의 결과도 일치했다.

## 1. 기존 표 VI 수치를 그대로 이어서 비교

원고의 재현율 0.825→0.830, 평균 FAR 0.155 및 범위 0.04–0.31→0.02–0.24는 A1–A4 × 5시드(20멤버)의 과거 경보 앙상블 결과다. 현재 표 V의 단일 시드 PP-Former 결과와 구분해야 한다.

''' + table(summary, 'historical_mixed69_40_alarm') + '''

평가 시즌 제외 시 범위는 0.018868–0.279330, 표준편차는 0.108476이었다. 전체 통합 시 범위는 0.018868–0.240223, 표준편차는 0.103266이었다. 범위 폭의 총 감소 0.049041 중 제외→통합 차이는 0.039106(기술적으로 약 79.7%)이지만, 표준편차의 총 감소 중 같은 차이는 약 21.5%다. 범위와 표준편차가 서로 다른 양상을 보이므로 “변동성 감소 대부분이 누출 때문”이라고 일반화할 수 없다. 이 비율은 관측된 차이의 산술 분해이며 인과 기여율이 아니다.

## 2. 현재 표 V의 PP-Former로 동일 조건 재평가

69개 시스템 사전학습, 시드 0, 폴드별 선택 c4/c2/c0/c4를 고정했다. 저장된 재추론 예측의 해시와 원 모델·검증 파일의 해시를 확인했으며, 시험 예측이 표 V의 local 예측과 일치함을 검증했다. 이 모델로 원고를 통일할 경우 아래 표 전체를 사용해야 한다.

''' + table(summary, 'latest69_tableV_point') + '''

현재 모델에서는 평가 시즌 제외 조건만으로도 범위 폭이 0.446927에서 0.273743으로 줄었고, 평가 시즌을 다시 포함하면 0.329268로 커졌다. 표준편차도 0.198446→0.119599→0.135429였다. 따라서 현재 모델에서 “평가 시즌 정보 포함 때문에 변동성이 축소된다”는 해석은 지지되지 않는다. 다만 제외 조건 역시 자료량과 구성이 함께 바뀌므로, 이를 순수한 자료량 효과로 단정하지 않는다.

## 3. 69개 시스템 전용 과거 경보 앙상블 감도분석

A1+A3 × 5시드(10멤버), 상위꼬리가중 손실 weight_hi_L0.4. 현재 표 V 모델과도, 기존 표 VI의 20멤버 모델과도 다르다.

''' + table(summary, 'legacy69_alarm') + '''

## 4. 코드로 확인한 실제 정의

- 이벤트: 해당 폴드 학습자료의 연령군별 ILI 75백분위수 q75 이상인 목표 주. 공인 유행기준이나 유행 시작 이벤트가 아니다.
- 경보: y_pred ≥ m × q75. 연령별 q75에 하나의 보정 배수 m을 곱한다. local/exclude는 평가 폴드마다 m이 다르고, 전체 pooled는 공통 m이다.
- 보정: 보정 예측을 합쳐 FPR 목표 0.15에 맞추는 기존 이분법([0.2, 5], 40회). 재현율 0.8 제약이나 F1 최대화가 아니다. 이산 표본·이분법 중간값 반환 때문에 실제 보정 FPR은 0.15보다 조금 클 수 있으므로 “0.15 이하 보장”이라고 쓰지 않는다. 실제 값은 l4_calibration_audit.csv에 있다.
- 기존 FAR는 FPR=FP/(FP+TN)이다. 혼동을 피하려면 본문·표에 FPR(오경보율)을 사용한다. FP/(TP+FP)는 별도 오경보 비율로 저장했다.
- 시즌 내에서는 7연령군 × 1–4주 horizon × 목표 주의 예측 결정을 합산해 confusion count와 지표를 계산한다. 같은 주라도 연령·horizon이 다르면 별도 평가점이다.
- 주 결과는 4개 평가 시즌 지표의 동일 가중 macro 평균이다. 범위는 4개 시즌 min–max, 표준편차는 ddof=1이다. 전체 4,690개 점을 합친 micro 지표도 CSV에 별도 저장했다. 28개 시즌×연령군 단위 통계가 아니다. F5는 부분 시즌이다.
- 통합 보정에서는 각 기여 폴드의 원래 q75로 보정 이벤트를 정의하고 m을 정한다. 평가에는 목표 폴드의 q75를 사용한다.

## 5. 보정 시즌 및 대조조건의 한계

시즌 표기는 코드의 시작 연도 라벨이다. n은 독립 주 수가 아니라 연령×horizon×목표 주의 보정 예측 수다.

| 평가 폴드(시즌) | 폴드별 보정 시즌(n) | 통합 보정에서 해당 시즌 제외(n) | 전체 통합(n) |
|---|---|---|---|
| F2 (2022) | 2018 (1,456) | 2018, 2019, 2023 (3,752) | 2018, 2019, 2022, 2023 (4,970) |
| F3 (2023) | 2019 (840) | 2018, 2019, 2022 (3,514) | 동일 (4,970) |
| F4 (2024) | 2022 (1,218) | 2018, 2019, 2022, 2023 (4,970) | 동일 (4,970) |
| F5 (2025) | 2023 (1,456) | 2018, 2019, 2022, 2023 (4,970) | 동일 (4,970) |

직접 평가 시즌 포함 여부가 바뀌는 것은 F2와 F3뿐이다. F4/F5의 제외·전체 통합 결과는 정확히 같다. 제외 후에도 F2에는 미래 2023 시즌이 남고, 일부 기여 예측은 목표 평가 시점 이후의 자료로 학습된 다른 폴드 모델에서 나온다. 따라서 이 대조를 완전한 “누출 없음”이라고 부를 수 없다. 제외→통합은 보정자료 수·구성도 함께 바꾸므로 “순수한 누출 효과” 추정도 아니다. 추가로 과거 보정 시즌만 남기는 pooled_past_cal_dates 감도분석을 CSV에 저장했지만, 이 역시 기여 모델의 학습 이력까지 제한하지는 않는다. 네 시즌만으로 유의성이나 인과효과를 주장하지 않는다.

## 6. 현재 표 V 모델 기준 본문 교체안

> L4에 따른 경보 성능 변화를 평가하기 위해, 폴드별 선택이 고정된 PP-Former의 동일 평가 예측에 세 가지 보정자료 구성을 적용하였다. 이벤트는 해당 폴드 학습 ILI의 연령군별 75백분위수 이상인 목표 주로 정의하고, 예측값이 이 기준의 m배 이상이면 경보를 발령하였다. m은 보정자료에서 오경보율 FPR=FP/(FP+TN)을 0.15에 맞추는 이분법으로 결정하였다. 각 시즌에서 연령군·예측 호라이즌·목표 주의 평가점을 합산하여 재현율과 FPR을 계산한 뒤, 네 시즌의 평균 및 FPR 표본 표준편차와 범위를 보고하였다. 폴드별 보정, 평가 시즌을 제외한 통합 보정, 전체 통합 보정에서 평균 재현율은 각각 0.698, 0.704, 0.702, 평균 FPR은 0.177, 0.162, 0.167이었다. FPR 표준편차는 0.198, 0.120, 0.135였으며, 범위는 각각 0.000–0.447, 0.000–0.274, 0.000–0.329였다. 평가 시즌 제외 조건에서도 시즌 간 변동이 감소했고, 해당 시즌을 포함한 조건에서는 제외 조건보다 변동이 증가했다. 따라서 본 실험은 통합 보정에 따른 변동 감소를 평가 시즌 정보 포함에만 귀속하는 해석을 지지하지 않는다. 평가 시즌 제외는 보정자료의 수와 구성도 바꾸며 다른 시간적 정보 경로를 완전히 차단하지 않으므로, 조건 간 차이는 보정자료 구성에 따른 기술적 비교로 해석하였다.

## 재현 및 산출물

프로젝트 루트에서 실행:

```bash
python l4_requantification_20261203/run.py
```

- l4_summary.csv: 모델 버전·조건별 macro/micro 요약
- l4_season_metrics.csv: 시즌별 지표 및 TP/FP/FN/TN
- l4_calibration_audit.csv: 보정자료 수, 시즌, 배수, 보정 FPR, 시간적 포함 여부
- l4_thresholds.csv / l4_decisions.csv: 실제 임계값 및 4,690개 점의 경보 결정
- l4_contrasts.csv: 조건 간 지표 차이
- input_manifest.json / checks.json: 입력 해시와 검증 결과
'''
    (HERE/'RESULTS_KO.md').write_text(report)
    A.R.dump(HERE/'input_manifest.json', A.INPUTS)
    A.R.dump(HERE/'checks.json', dict(passed=True, new_training=False, new_inference=False,
        versions=list(versions), points_per_version_mode=4690, season_count=4, sd_ddof=1,
        original_published_results_reproduced=True, previous_control_results_reproduced=True,
        unchanged_test_predictions_across_modes=True, independent_confusion_counts_verified=True,
        exclusion_donors_verified=True, latest_checkpoint_hashes_verified=True,
        latest_test_predictions_max_abs=float(np.max(np.abs(actual.y_pred-reference.y_pred))),
        f4_f5_excluded_and_pooled_identical=True, completed=A.R.now()))
    print(summary[summary['mode'].isin(MODES)].to_string(index=False))
    print('All L4 checks passed. Report:', HERE/'RESULTS_KO.md')


if __name__ == '__main__':
    main()
