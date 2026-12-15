"""Rescore the locked Section VIII ensembles under the existing L5 masks."""
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'korea_six_models_20261123'
OLD = ROOT / 'l5_multimodel_20261203'
KEY = ['fold', 'split', 'age_group', 'horizon', 'date']
MAIN = ['PP-Former', 'Persistence', 'Ridge-AT', 'GBM-AT', 'PatchTST']
NEURAL = ['PP-Former', 'PatchTST', 'TimeMixer', 'TimeBridge', 'iTransformer', 'ModernTCN']
BASELINES = ['Persistence', 'Ridge-AT', 'GBM-AT', 'GBM-tuned']
ALL = MAIN + ['TimeBridge', 'TimeMixer', 'ModernTCN', 'iTransformer', 'GBM-tuned']
INPUTS = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return path


def read(path):
    return pd.read_csv(track(path))


def js(path):
    return json.loads(track(path).read_text())


def dump(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def ordered(data):
    assert not data.duplicated(KEY).any()
    return data.sort_values(KEY).reset_index(drop=True)


def reference(data, ref):
    pd.testing.assert_frame_equal(data[KEY], ref[KEY])
    np.testing.assert_allclose(data[['y_true', 'sd']], ref[['y_true', 'sd']], rtol=0, atol=1e-10)
    assert np.isfinite(data[['y_true', 'y_pred', 'sd']]).all().all()
    assert data.sd.gt(0).all()


def score(data):
    return data.groupby(['fold', 'age_group', 'horizon']).ae_scaled.mean().groupby('fold').mean().mean()


def independent_score(data):
    seasons = []
    for _, fold in data.groupby('fold'):
        cells = []
        for _, cell in fold.groupby(['age_group', 'horizon']):
            cells.append(sum(abs(r.y_pred-r.y_true)/r.sd for r in cell.itertuples()) / len(cell))
        seasons.append(sum(cells)/len(cells))
    return sum(seasons)/len(seasons)


def table(summary, names, suffix):
    lines = ['| 모델 | 전체 평가집합 (4,690개) | 26주 입력 조건 적용 평가집합 (4,410개) | sMAE 변화량 | 순위 변화 |',
             '|---|---:|---:|---:|---:|']
    for name in names:
        row = summary.loc[name]
        lines.append(f'| {name} | {row.full:.5f} | {row.restricted:.5f} | {row.delta:+.5f} | '
                     f'{int(row[f"full_rank_{suffix}"])} → {int(row[f"restricted_rank_{suffix}"])} |')
    return '\n'.join(lines)


def main():
    track(Path(__file__))
    track(HERE / 'PROTOCOL_KO.md')
    dump('analysis_locked.json', dict(date='2026-12-05', main=MAIN, all_models=ALL,
         neural_source='korea_six_models_20261123/selection_locked.json',
         previously_seen_results=True, new_selection=False, protocol_sha256=sha(HERE/'PROTOCOL_KO.md')))
    verified = js(SOURCE / 'summary/verification.json')
    assert verified['passed']
    for name in ['test_predictions.csv', 'fixed_test_keys.csv', 'comparison.csv', 'selected_configurations.csv']:
        assert sha(track(SOURCE/'summary'/name)) == verified['artifacts'][name]
    locked = js(SOURCE/'selection_locked.json')
    assert locked['test_scoring_before_lock'] is False
    expected = ordered(read(SOURCE/'summary/fixed_test_keys.csv'))
    final = read(SOURCE/'summary/test_predictions.csv')
    assert set(final.model) == set(NEURAL)
    ref = ordered(final[final.model.eq('PP-Former')])
    assert len(ref) == 4690
    pd.testing.assert_frame_equal(ref[KEY], expected[KEY])

    # Reconstruct every final neural ensemble from its locked constituent outputs.
    members = []
    max_difference = 0.0
    for selection in locked['selections']:
        model, fold = selection['model'], selection['fold']
        target = ordered(final[(final.model == model) & (final.fold == fold)])
        outputs = []
        for job_id in selection['members']:
            folder = SOURCE/'jobs'/job_id
            complete = js(folder/'complete.json')
            evaluation = js(folder/'evaluation_complete.json')
            assert sha(track(folder/'predictions.csv')) == evaluation['sha256']
            job = read(folder/'predictions.csv')
            job = ordered(job[job.split.eq('test')])
            reference(job, target)
            outputs.append(job.y_pred.to_numpy())
            members.append(dict(model=model, fold=fold, job=job_id,
                candidate=complete['job']['spec']['candidate'], seed=complete['job']['seed'],
                source=complete['job']['spec']['source'], weight=1/len(selection['members'])))
        mean = np.mean(outputs, axis=0)
        np.testing.assert_allclose(mean, target.y_pred, rtol=0, atol=1e-10)
        max_difference = max(max_difference, float(np.max(np.abs(mean-target.y_pred))))
        assert target.members.eq(len(outputs)).all()

    # Rebuild eligibility with the original data pipeline and compare both old masks.
    sys.path.insert(0, str(ROOT/'l3_selection_20261202'))
    import run as R
    old_manifest = js(OLD/'input_manifest.json')
    for name in ['source/dataset.py', 'source/splits.py', 'source/protocol.py', 'inputs/kr_weekly_panel.csv']:
        path = SOURCE/name
        assert sha(track(path)) == old_manifest[str(path.relative_to(ROOT))]
    track(ROOT/'l3_selection_20261202/run.py')
    T, _ = R.imports()
    eligible = []
    for fold in T.make_folds(nested=True):
        for age in T.AGE_GROUPS:
            fd = T.FoldData(fold, age, seq_len=26, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            for h in range(1, 5):
                _, targets = fd.test_targets(h)
                eligible.extend(dict(fold=fold.fold_id, split='test', age_group=age, horizon=h,
                    date=str(pd.Timestamp(fd.dates[j]).date()), retained=True) for j in targets)
    mask = expected.merge(pd.DataFrame(eligible), on=KEY, how='left', validate='one_to_one')
    mask['retained'] = mask.retained.eq(True)
    for path in [OLD/'evaluation_mask.csv', ROOT/'l5_requantification_20261203/evaluation_mask.csv']:
        pd.testing.assert_frame_equal(mask, ordered(read(path)))
    assert len(mask) == 4690 and mask.retained.sum() == 4410
    excluded = mask[~mask.retained]
    assert set(excluded.fold) == {'F2'}
    assert excluded.groupby(['age_group', 'horizon']).size().eq(10).all()

    frames = [final[KEY+['model', 'y_true', 'y_pred', 'sd', 'members']].assign(version='VIII_final_ensemble')]
    baseline_choices = []
    for model in BASELINES:
        folder = ROOT/'l3_selection_20261202/models'/model
        check = js(folder/'verification.json')
        lock = js(folder/'selection_locked.json')
        assert check['passed']
        assert sha(track(folder/'test_predictions.csv')) == check['predictions_sha256']
        assert sha(folder/'selection_locked.json') == check['selection_sha256']
        raw = read(folder/'test_predictions.csv')
        data = raw[raw['mode'].eq('local')].copy()
        data['model'] = model
        data['members'] = 1
        data['version'] = 'L3_local_fixed_baseline'
        frames.append(data[KEY+['model', 'y_true', 'y_pred', 'sd', 'members', 'version']])
        for fold, candidate in lock['local'].items():
            assert data.loc[data.fold.eq(fold), 'candidate'].eq(candidate).all()
            baseline_choices.append(dict(model=model, fold=fold, candidate=candidate, seed=lock['seed']))
    data = pd.concat(frames, ignore_index=True)
    assert set(data.model) == set(ALL)
    for _, group in data.groupby('model'):
        reference(ordered(group), ref)
    data = data.merge(mask, on=KEY, validate='many_to_one')
    data['ae_scaled'] = (data.y_pred-data.y_true).abs()/data.sd
    rows, cells = [], []
    for model, group in data.groupby('model'):
        for pointset, subset in [('full', group), ('restricted', group[group.retained]), ('excluded', group[~group.retained])]:
            value = score(subset)
            np.testing.assert_allclose(value, independent_score(subset), rtol=0, atol=1e-12)
            rows.append(dict(model=model, pointset=pointset, n=len(subset), smae=value))
            cell = subset.groupby(['fold', 'age_group', 'horizon']).ae_scaled.agg(['mean', 'size']).reset_index()
            cells.append(cell.assign(model=model, pointset=pointset))
    scores = pd.DataFrame(rows)
    summary = scores.pivot(index='model', columns='pointset', values='smae').reindex(ALL)
    summary['delta'] = summary.restricted-summary.full
    for suffix, names in [('main5', MAIN), ('all10', ALL), ('neural6', NEURAL)]:
        for pointset in ['full', 'restricted']:
            summary[f'{pointset}_rank_{suffix}'] = summary.loc[names, pointset].rank(method='min')
    original = read(SOURCE/'summary/comparison.csv').set_index('model')
    np.testing.assert_allclose(summary.loc[NEURAL, 'full'], original.loc[NEURAL, 'smae_raw'], rtol=0, atol=1e-12)
    prior = read(OLD/'all_models_summary.csv').set_index('model')
    np.testing.assert_allclose(summary.loc[BASELINES, ['full', 'restricted']], prior.loc[BASELINES, ['full', 'restricted']], rtol=0, atol=1e-12)
    pairs = []
    for a, b in combinations(ALL, 2):
        before = summary.loc[a, 'full']-summary.loc[b, 'full']
        after = summary.loc[a, 'restricted']-summary.loc[b, 'restricted']
        pairs.append(dict(model_a=a, model_b=b, gap_full=before, gap_restricted=after,
                          rank_reversal=bool(before*after < 0), both_main=a in MAIN and b in MAIN))
    pairwise = pd.DataFrame(pairs)
    reversals = pairwise[pairwise.rank_reversal & pairwise.both_main]
    changed = summary.loc[MAIN].query('full_rank_main5 != restricted_rank_main5')
    main_table = table(summary, MAIN, 'main5')
    caption = '**표 VII. 평가집합 구성에 따른 모델별 예측 성능 및 순위 변화(L5).** 전체 4,690개 평가점 중 26주 입력창의 유효성 조건을 만족하는 4,410개를 비교하였다. 자료 공백으로 F2의 280개 평가점이 제외되었다.'
    manuscript = f'''## D. 평가집합 구성에 따른 평가 편향(L5)

**L5 (평가집합 구성에 따른 편향).** 후보 모델의 입력 조건이나 개발 과정의 설정에 따라 평가집합이 변경되어 예측 성능 및 모델 간 상대적 성능 차이가 달라지는 경우이다.

L5에 따른 평가집합 민감도를 정량화하기 위해 모델 개발 과정에서 입력 길이의 변경으로 기존 평가점이 제외되는 상황을 재현하였다. 사전에 정의한 공통 평가집합을 기준으로 사용하고, 26주 입력창의 유효성 조건을 적용하여 확장된 입력 구간에 자료 공백이 포함된 평가점을 제외하였다. PP-Former, Persistence, Ridge-AT, GBM-AT 및 PatchTST를 비교하였다. PP-Former·PatchTST는 VIII절 한국 성능 비교에서 검증자료로 선택한 최종 앙상블을 사용하였으며, Persistence·Ridge-AT·GBM-AT는 기존 폴드별 조건의 예측을 유지하였다. 따라서 L3의 제한된 후보·단일 시드 진단과는 신경망 모델 구성이 다르다.

각 모델의 가중치와 예측값, sMAE의 표준화 분모 및 집계 방식을 고정하고 평가집합만 변경하였다. 26주 조건은 평가점 포함 여부에만 적용했으며, 신경망의 실제 입력 길이는 16주로 유지하였다. 추가 학습, 모델 재선택 및 예측값 보정은 수행하지 않았다.

{caption}

{main_table}

주: 변화량은 제한 평가집합−전체 평가집합이며, 순위는 표에 제시한 5개 모델의 반올림 전 sMAE를 기준으로 산출하였다. sMAE는 학습자료의 연령군별 ILI 표준편차로 정규화한 절대오차를 시즌×연령군×예측기간 셀에서 평균한 뒤 네 시즌을 동일 가중하여 계산하였다. 제외된 280개는 F2의 7개 연령군×4개 예측기간×각 10개 평가점이며, 독립적인 280주를 뜻하지 않는다. 신경망은 검증 기반 5/10구성원 앙상블이고, 전통모델은 기존 제한 후보 탐색의 고정 모델이므로 모든 모델의 탐색 예산이 동일한 비교는 아니다.

표 VII에서 5개 모델 모두 제한 평가집합의 sMAE가 감소했으나 감소 폭은 모델마다 달랐다. PP-Former는 {summary.loc['PP-Former', 'full']:.5f}에서 {summary.loc['PP-Former', 'restricted']:.5f}로 감소했으며 두 평가집합 모두 1위를 유지하였다. Persistence·Ridge-AT·GBM-AT·PatchTST의 순위는 변화하였다. {len(reversals)}개 모델 쌍에서 순위가 역전되었으며, 이는 기술적 순위 변화로 통계적 유의성을 의미하지 않는다.

이 결과는 모델과 예측값을 변경하지 않더라도 평가집합 구성에 따라 모델별 오차와 상대적 성능이 달라질 수 있음을 보여준다. 다만 서로 다른 목표 평가집합에서 얻은 점수의 차이 자체가 곧 부당한 편향의 크기를 의미하지는 않는다. 본 실험은 원래 목표로 한 평가집합을 모델 개발 조건에 따라 사후 제한할 때의 민감도를 나타낸다. 따라서 공통 평가집합을 후보 모델의 개발 및 선택 과정과 독립적으로 정의하고, 동일한 포함 기준을 모든 비교모델에 적용하며 전체·제한 평가집합의 결과와 제외 내역을 함께 보고해야 한다.
'''
    (HERE/'MANUSCRIPT_D_KO.md').write_text(manuscript)
    reversal_text = '; '.join(f'{r.model_a} / {r.model_b}' for r in reversals.itertuples()) or '없음'
    report = f'''# VIII절 최종 모델 기반 L5 재산출 — 2026-12-05

VIII절의 최종 연령군별 모델을 사용했다. 기존 단일 시드 결과와 최종 6개 신경망의 제한 결과를 이미 열람한 후속 분석이며, 새로운 독립 검증이 아니다. 저장된 예측을 재집계했으며 추가 학습·추론·후보 선택은 없다.

## 본문 5개 모델

{main_table}

순위가 바뀐 모델은 {len(changed)}개, 순위 역전 쌍은 {len(reversals)}개: {reversal_text}.

## VIII절 신경망 6개

{table(summary, NEURAL, 'neural6')}

## 전체 10개

{table(summary, ALL, 'all10')}

## 모델 구성과 검증

- 신경망 6개 모두 VIII절 잠금 파일의 최종 앙상블을 사용했다. 각 구성원의 저장 시험 예측을 평균하여 VIII절 예측과 일치함을 확인했다. 최대 절대 차이: {max_difference:.3g}.
- Persistence, Ridge-AT, GBM-AT, GBM-tuned는 기존 local 모델이며, 신경망과 동일한 탐색 예산을 거친 모델이라고 주장하지 않는다.
- 10개 모델의 4,690개 키·정답·분모 일치, 원자료에서 재구성한 26주 마스크의 기존 마스크 일치, 독립 루프 집계를 검증했다. VIII절 전체 점수와 기존 전통모델 전체/제한 점수를 재현했다.
- 후보·코퍼스·시드·앙상블이 함께 달라졌으므로 기존 단일 시드 대비 개선량을 한 요인의 효과로 해석하지 않는다. PP가 항상 우월하거나 순위 차이가 유의하다는 주장을 추가하지 않는다.
- VIII절 PP에는 북반구 사전학습 후보도 포함된다. 새 L5 모델을 '69개 전체 코퍼스만 사용한 단일 시드'로 기술하면 안 된다. L3·L4 원 결과는 이 실행으로 변경되지 않는다.
- 원고 E절 L5 요약의 '5개 모두 감소, 4개 모델 순위 변화'는 새 본문 5개 결과에서도 성립한다. 본문 비교모델을 VIII절 신경망 6개로 바꾸면 순위 변화가 없으므로 그 문장을 그대로 사용할 수 없다.

## 파일

- MANUSCRIPT_D_KO.md: 본문·표·주석 교체안.
- table_vii_main.csv / all_models_summary.csv / neural6_summary.csv: 반올림 전 점수와 순위.
- paired_predictions.csv / evaluation_mask.csv / excluded_points.csv: 고정 예측과 포함 여부.
- neural_members.csv / baseline_choices.csv: 사용한 모델 구성.
- scores.csv / cell_scores.csv / season_scores.csv / pairwise_comparisons.csv: 집계 상세.
- checks.json / input_manifest.json / output_manifest.json: 검증 및 파일 해시.

재현: `python l5_final_models_20261205/analyze.py`
'''
    (HERE/'RESULTS_KO.md').write_text(report)
    for name, frame in [('table_vii_main.csv', summary.loc[MAIN]), ('all_models_summary.csv', summary),
                        ('neural6_summary.csv', summary.loc[NEURAL])]:
        frame.rename_axis('model').to_csv(HERE/name)
    cell_data = pd.concat(cells, ignore_index=True)
    seasons = cell_data.groupby(['model', 'pointset', 'fold']).agg(smae=('mean', 'mean'), n=('size', 'sum')).reset_index()
    for name, frame in [('scores.csv', scores), ('cell_scores.csv', cell_data), ('season_scores.csv', seasons),
                        ('paired_predictions.csv', data), ('evaluation_mask.csv', mask), ('excluded_points.csv', excluded),
                        ('neural_members.csv', pd.DataFrame(members)), ('baseline_choices.csv', pd.DataFrame(baseline_choices)),
                        ('pairwise_comparisons.csv', pairwise)]:
        frame.to_csv(HERE/name, index=False)
    dump('checks.json', dict(passed=True, completed=datetime.now(timezone(timedelta(hours=9))).isoformat(),
        models=ALL, n_full=4690, n_restricted=4410, n_excluded=280, same_keys_targets_sd=True,
        mask_rebuilt_from_panel=True, constituent_prediction_hashes_verified=True,
        neural_ensembles_reconstructed=True, max_ensemble_difference=max_difference,
        original_scores_reproduced=True, baseline_scores_reproduced=True,
        independent_aggregation_verified=True, new_training=False, new_inference=False,
        new_selection=False, main_rank_changed_models=len(changed), main_rank_reversal_pairs=len(reversals)))
    dump('input_manifest.json', INPUTS)
    dump('output_manifest.json', {p.name: sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'output_manifest.json'})
    print(main_table)
    print('All checks passed.')


if __name__ == '__main__':
    main()
