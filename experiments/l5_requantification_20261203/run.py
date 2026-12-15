"""L5: fixed 69-system-source checkpoints, two evaluation masks, no training."""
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
sys.path.insert(0, str(ROOT/'l3_selection_20261202'))
import run as R

INPUTS = {}


def track(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = R.sha(path)
    return path


def read(path):
    return pd.read_csv(track(path))


def read_json(path):
    return json.loads(track(path).read_text())


def main():
    T, D = R.imports()
    for path in [Path(__file__), R.HERE/'run.py', R.HERE/'PROTOCOL_KO.md',
                 R.SOURCE/'source/dataset.py', R.SOURCE/'source/splits.py',
                 R.SOURCE/'source/protocol.py', R.SOURCE/'inputs/kr_weekly_panel.csv']:
        track(path)
    corpus = read(R.SOURCE/'inputs/pretrain_big.csv')
    assert corpus.country.nunique() == 69
    expected = read(R.SOURCE/'summary/fixed_test_keys.csv').sort_values(R.KEY).reset_index(drop=True)
    assert len(expected) == 4690 and not expected.duplicated(R.KEY).any()
    models, selected, corpus_rows = {}, [], []
    for model in ['PP-Former', 'Ridge-AT']:
        folder = R.HERE/'models'/model
        verification = read_json(folder/'verification.json')
        lock = read_json(folder/'selection_locked.json')
        assert verification['passed']
        assert R.sha(folder/'selection_locked.json') == verification['selection_sha256']
        assert R.sha(folder/'test_predictions.csv') == verification['predictions_sha256']
        data = read(folder/'test_predictions.csv')
        data = R.sorted_frame(data[data['mode'].eq('local')])
        pd.testing.assert_frame_equal(data[R.KEY], expected)
        for fold, candidate in lock['local'].items():
            assert data.loc[data.fold.eq(fold), 'candidate'].eq(candidate).all()
            selected.append(dict(model=model, fold=fold, candidate=candidate, mode='local', seed=lock['seed']))
            if model == 'PP-Former':
                assert lock['specs'][candidate]['source'] == 'big'
                provenance = lock['provenance'][f'{fold}_{candidate}']
                folder_job = ROOT/provenance['path']
                for name, digest in provenance['hashes'].items():
                    assert R.sha(track(folder_job/name)) == digest
                meta = read_json(folder_job/'complete.json')
                assert meta['job']['spec']['source'] == 'big' and meta['config']['pretrain']
                source_audit = read(folder_job/'source_split_audit.csv')
                corpus_rows.append(dict(fold=fold, candidate=candidate, source='big',
                    corpus_systems=69, source_cutoff=meta['source_cutoff'],
                    train_systems=int(source_audit.loc[source_audit.n_train.gt(0), 'country'].nunique())))
            else:
                name = f'{fold}_{candidate}.pkl'
                assert R.sha(track(folder/name)) == lock['provenance'][name]
        models[model] = data
    R.same_reference(models['PP-Former'], models['Ridge-AT'])

    # Rebuild eligibility from the input panel, not from old L5 result files.
    eligibility, removal_audit = [], []
    for fold in T.make_folds(nested=True):
        for age in T.AGE_GROUPS:
            fd16 = T.FoldData(fold, age, seq_len=16, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            fd26 = T.FoldData(fold, age, seq_len=26, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            for h in range(1, 5):
                origins16, targets16 = fd16.test_targets(h)
                _, targets26 = fd26.test_targets(h)
                retained = set(targets26)
                for origin, target in zip(origins16, targets16):
                    key = dict(fold=fold.fold_id, split='test', age_group=age, horizon=h,
                               date=str(pd.Timestamp(fd16.dates[target]).date()))
                    eligibility.append(dict(**key, retained=target in retained))
                    if target not in retained:
                        start = origin - 26 + 1 - fd26.max_lag
                        assert fd16._span_ok(origin) and not fd26._span_ok(origin)
                        invalid = np.where(~fd26.valid[max(0, start):origin+1])[0] + max(0, start)
                        removal_audit.append(dict(**key, origin_date=str(pd.Timestamp(fd26.dates[origin]).date()),
                            reason='invalid_extended_input_span' if len(invalid) else 'insufficient_history',
                            invalid_dates='|'.join(str(pd.Timestamp(fd26.dates[i]).date()) for i in invalid)))
    eligibility = pd.DataFrame(eligibility)
    assert not eligibility.duplicated(R.KEY).any()
    mask = expected.merge(eligibility, on=R.KEY, how='left', validate='one_to_one')
    assert mask.retained.notna().all() and mask.retained.sum() == 4410
    removed = pd.DataFrame(removal_audit).merge(mask[~mask.retained][R.KEY], on=R.KEY, validate='one_to_one')
    assert len(removed) == 280 and set(removed.fold) == {'F2'}
    assert removed.reason.eq('invalid_extended_input_span').all()
    assert removed.groupby(['age_group', 'horizon']).size().eq(10).all()
    mask.to_csv(HERE/'evaluation_mask.csv', index=False)
    removed.to_csv(HERE/'excluded_points.csv', index=False)
    mask.groupby(['fold', 'horizon']).retained.agg(n_original='size', n_retained='sum').reset_index().to_csv(HERE/'counts.csv', index=False)

    scores, cells, seasons, paired = [], [], [], []
    for model, data in models.items():
        data = data.merge(mask, on=R.KEY, how='left', validate='one_to_one')
        data['standardized_absolute_error'] = (data.y_pred-data.y_true).abs()/data.sd
        paired.append(data)
        for pointset, sub in [('fixed4690', data), ('restricted4410', data[data.retained]), ('excluded280', data[~data.retained])]:
            cell = sub.groupby(['fold', 'age_group', 'horizon']).standardized_absolute_error.agg(smae='mean', n='size').reset_index()
            season = cell.groupby('fold').smae.mean().reset_index()
            score = float(season.smae.mean())
            np.testing.assert_allclose(score, R.score(sub), rtol=0, atol=1e-14)
            scores.append(dict(model=model, pointset=pointset, n=len(sub), smae=score))
            cells.append(cell.assign(model=model, pointset=pointset))
            seasons.append(season.assign(model=model, pointset=pointset))
    scores = pd.DataFrame(scores)
    comparisons = []
    for pointset in ['fixed4690', 'restricted4410']:
        g = scores[scores.pointset.eq(pointset)].set_index('model')
        pp, ridge = g.loc['PP-Former', 'smae'], g.loc['Ridge-AT', 'smae']
        comparisons.append(dict(pointset=pointset, n=int(g.loc['PP-Former', 'n']),
            pp_smae=pp, ridge_smae=ridge, pp_minus_ridge=pp-ridge,
            pp_improvement_pct=100*(ridge-pp)/ridge))
    comp = pd.DataFrame(comparisons)
    scores.to_csv(HERE/'scores.csv', index=False)
    comp.to_csv(HERE/'table_vii.csv', index=False)
    pd.concat(cells).to_csv(HERE/'cell_scores.csv', index=False)
    pd.concat(seasons).to_csv(HERE/'season_scores.csv', index=False)
    pd.concat(paired).to_csv(HERE/'paired_predictions.csv', index=False)
    pd.DataFrame(selected).to_csv(HERE/'fixed_models.csv', index=False)
    pd.DataFrame(corpus_rows).to_csv(HERE/'pretraining_provenance.csv', index=False)
    # Regression comparison only after the new mask and all metrics are calculated.
    previous = read(ROOT/'selection_calibration_controls_20261203/l5_comparison.csv')
    previous = previous[previous.pp_version.eq('PP-Former') & previous['mode'].eq('local')]
    np.testing.assert_allclose(comp[['pp_smae', 'ridge_smae', 'pp_improvement_pct']],
        previous[['pp_smae', 'ridge_smae', 'pp_improvement_pct']], rtol=0, atol=1e-12)
    a, b = comp.iloc[0], comp.iloc[1]
    table = f'''| 평가 항목 | 사전 정의 평가집합 | 모델 의존적 평가집합 |
|---|---:|---:|
| 공통 평가점 수 | {int(a.n):,} | {int(b.n):,} |
| 제외된 평가점 수 | 0 | {int(a.n-b.n):,} |
| PP-Former sMAE | {a.pp_smae:.4f} | {b.pp_smae:.4f} |
| Ridge-AT sMAE | {a.ridge_smae:.4f} | {b.ridge_smae:.4f} |
| PP-Former − Ridge-AT sMAE | {a.pp_minus_ridge:.4f} | {b.pp_minus_ridge:.4f} |
| Ridge-AT 대비 PP-Former sMAE 개선율 | {a.pp_improvement_pct:.2f}% | {b.pp_improvement_pct:.2f}% |
'''
    replacement = f'''## D. 평가집합 구성에 따른 평가 편향(L5)

시계열 예측 모델은 입력자료의 길이와 구성에 따라 예측 가능한 시점이 달라질 수 있다. 후보 모델의 입력 조건이나 개발 과정의 설정에 따라 평가집합을 변경하면 예측 성능과 모델 간 상대적 성능 차이가 달라질 수 있다.

L5를 정량화하기 위해 69개 감시 시스템으로 구성된 원천 코퍼스를 이용해 사전학습한 PP-Former를 사용하고, Ridge-AT와 비교하였다. 두 모델은 표 V의 폴드별 선택 조건으로 고정하였다. 사전에 정의한 4,690개 공통 평가점과 이 중 26주 입력창의 유효성 조건을 만족하는 평가점의 교집합을 비교하였다. 모델 가중치, 예측값, 표준화 분모 및 지표 집계 방식을 동일하게 유지하고 평가집합만 변경하였다.

**표 VII. 평가집합 구성에 따른 모델 간 상대적 성능 변화(L5)**

{table}
주: PP-Former는 69개 감시 시스템 원천 코퍼스 기반 사전학습 모델이며, 시드 0과 폴드별 선택을 고정하였다. 원천자료는 기존 실험의 폴드별 날짜 절단 및 유효 입력창 필터를 그대로 적용하였다. 개선율은 100 × (sMAE_Ridge − sMAE_PP) / sMAE_Ridge로 계산하며, 음수는 PP-Former의 오차가 더 큼을 의미한다. 두 모델의 실제 입력 길이는 16주로 유지하고, 26주는 평가점의 포함 여부에만 적용하였다.

26주 입력창 조건을 적용하면 280개({100*(a.n-b.n)/a.n:.1f}%) 평가점이 제외되었다. 제외된 점은 모두 F2에 속하며, 각 연령군·예측 호라이즌 조합에서 10개씩 제외되었다. 이는 확장된 입력 구간이 자료 공백을 포함하기 때문이다. PP-Former의 sMAE는 {a.pp_smae:.4f}에서 {b.pp_smae:.4f}로, Ridge-AT는 {a.ridge_smae:.4f}에서 {b.ridge_smae:.4f}로 감소하였다. 그러나 Ridge-AT의 오차 감소가 더 커 PP-Former의 상대적 열위는 {-a.pp_improvement_pct:.2f}%에서 {-b.pp_improvement_pct:.2f}%로 확대되었고, sMAE 차이도 {a.pp_minus_ridge:.4f}에서 {b.pp_minus_ridge:.4f}로 증가하였다.

이 결과는 모델과 예측값을 변경하지 않더라도 평가집합의 구성에 따라 모델 간 상대적 성능 차이가 달라질 수 있음을 보여준다. 본 실험에서는 두 조건 모두 Ridge-AT의 sMAE가 더 낮아 순위 역전은 발생하지 않았다. 따라서 후보 모델의 개발·선택 과정과 독립적으로 평가집합을 사전 정의하고, 평가점 제외 기준과 제외 내역을 명시하며, 모든 비교모델을 동일한 평가점에서 평가해야 한다.
'''
    (HERE/'MANUSCRIPT_D_KO.md').write_text(replacement)
    (HERE/'RESULTS_KO.md').write_text(f'''# L5 재정량화 — 2026-12-03

현재 표 V 및 L4 재분석의 latest69_tableV_point와 동일한 PP-Former를 사용했다. 과거 26개 시스템 모델의 3.4%→5.5% 수치를 아래 결과로 교체한다. 이번 실행에서는 재학습, 재추론, 모델 재선택 또는 보정을 하지 않았다.

{table}
PP-Former의 상대적 열위는 {-a.pp_improvement_pct:.2f}%→{-b.pp_improvement_pct:.2f}%로 확대되었다. 기존 “우위가 증가했다”는 문장을 유지할 수 없다. 선택 조건은 local, PP 후보는 F2/F3/F4/F5에서 c4/c2/c0/c4이며, Ridge는 모두 c3(alpha=100)이다.

## 검증 및 집계

- 저장 예측 및 선택 파일, 선택된 PP 체크포인트·검증 파일, Ridge 모델 파일의 해시를 검증했다.
- 원천 pretrain_big.csv의 country 식별자는 69개다. 이는 전체 코퍼스 수이며 폴드별 시간 절단 후 69개가 모두 학습에 기여했다는 뜻은 아니다. 실제 기여 수는 pretraining_provenance.csv에 기록했다.
- 원자료에서 16주/26주 입력 유효성을 다시 계산했다. 16주 평가지점 4,690개 중 26주 조건으로 4,410개가 남았고, 제외된 280개 모두 확장 입력 구간의 invalid 행 때문에 제외됨을 확인했다. 원인별 날짜는 excluded_points.csv에 기록했다.
- 평가점은 (fold, age_group, horizon, target date) 단위다. 280개는 독립적인 280주가 아니다. F2의 7연령군 × 4호라이즌 × 각 10개 평가점이다.
- 표준화 절대오차는 abs(y_pred−y_true)/학습 ILI 표준편차다. 각 시즌×연령군×호라이즌 셀의 평균을 낸 뒤, 시즌 내 28개 셀을 동일 가중 평균하고 네 시즌을 동일 가중 평균한다. 모든 점을 합친 micro 평균이 아니다. 두 평가집합에서 분모는 고정이다.
- 전체 예측은 paired_predictions.csv에 한 번씩 저장하고 retained 열로 평가집합을 구분했다. 평가집합별로 예측값을 변경하지 않았다.
- 제외된 F2 평가점의 성능은 scores.csv의 excluded280에 별도 저장했다. 이 값은 한 시즌의 통계이므로 네 시즌 요약과 직접 가중 합산하지 않는다.
- 기존 저장 대조분석과 새로 계산한 점수의 일치를 확인했다. F5는 부분 시즌이며, 이 실험은 고정 체크포인트·시드 0에 조건부인 평가집합 민감도 분석이다.

## 재현

```bash
python l5_requantification_20261203/run.py
```

본문 교체안: MANUSCRIPT_D_KO.md. 원고 파일은 자동으로 덮어쓰지 않았다. 표 VII 수치: table_vii.csv. 점별 마스크: evaluation_mask.csv. 시즌·셀별 점수: season_scores.csv, cell_scores.csv. 입력 해시와 검증: input_manifest.json, checks.json.
''')
    R.dump(HERE/'input_manifest.json', INPUTS)
    R.dump(HERE/'checks.json', dict(passed=True, new_training=False, new_inference=False,
        model_selection='fixed_local', corpus_systems=69, seed=0, n_fixed=4690, n_restricted=4410,
        n_excluded=280, excluded_only_fold='F2', excluded_input_spans_verified=True,
        input_and_checkpoint_hashes_verified=True, same_keys_targets_sd_across_models=True,
        independent_macro_aggregation_verified=True, earlier_control_results_reproduced=True,
        completed=R.now()))
    print(comp.to_string(index=False))
    print('All L5 checks passed:', HERE/'RESULTS_KO.md')


if __name__ == '__main__':
    main()
