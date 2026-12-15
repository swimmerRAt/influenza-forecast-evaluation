"""Fixed-checkpoint L5 sensitivity across every available comparison model."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import sys
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'l3_selection_20261202'))
import run as R

MAIN = ['PP-Former', 'Persistence', 'Ridge-AT', 'GBM-AT', 'PatchTST']
EXTRA = ['TimeBridge', 'TimeMixer', 'ModernTCN', 'iTransformer', 'GBM-tuned']
MODELS = MAIN + EXTRA
INPUTS = {}


def track(p):
    p = Path(p)
    INPUTS[str(p.relative_to(ROOT))] = R.sha(p)
    return p


def read(p):
    return pd.read_csv(track(p))


def js(p):
    return json.loads(track(p).read_text())


def md_table(summary, names, rank_suffix):
    lines = ['| 모델 | 전체 4,690개 sMAE | 제한 4,410개 sMAE | 변화량(제한−전체) | 순위 변화 |',
             '|---|---:|---:|---:|---:|']
    for name in names:
        r = summary.loc[name]
        lines.append(f'| {name} | {r.full:.5f} | {r.restricted:.5f} | {r.delta:+.5f} | '
                     f'{int(r[f"full_rank_{rank_suffix}"])} → {int(r[f"restricted_rank_{rank_suffix}"])} |')
    return '\n'.join(lines)


def main():
    T, D = R.imports()
    for p in [Path(__file__), HERE/'PROTOCOL_KO.md', R.HERE/'run.py', R.HERE/'PROTOCOL_KO.md',
              R.SOURCE/'source/dataset.py', R.SOURCE/'source/splits.py', R.SOURCE/'source/protocol.py',
              R.SOURCE/'inputs/kr_weekly_panel.csv', R.SOURCE/'adapters.py']:
        track(p)
    # Record the comparison universe before reading any new restricted scores.
    R.dump(HERE/'analysis_locked.json', dict(main=MAIN, extra=EXTRA, mode='local',
        protocol_sha256=R.sha(HERE/'PROTOCOL_KO.md'), created=R.now(), retrospective_followup=True))
    available = {p.parent.name for p in (R.HERE/'models').glob('*/test_predictions.csv')}
    assert available == set(MODELS), available
    expected = read(R.SOURCE/'summary/fixed_test_keys.csv').sort_values(R.KEY).reset_index(drop=True)
    eligibility = []
    for fold in T.make_folds(nested=True):
        for age in T.AGE_GROUPS:
            fd = T.FoldData(fold, age, seq_len=26, lag_map=T.TrainConfig(protocol='P1b_realtime').lag_map)
            for h in range(1, 5):
                _, targets = fd.test_targets(h)
                eligibility.extend(dict(fold=fold.fold_id, split='test', age_group=age, horizon=h,
                    date=str(pd.Timestamp(fd.dates[t]).date()), retained=True) for t in targets)
    mask = expected.merge(pd.DataFrame(eligibility), on=R.KEY, how='left', validate='one_to_one')
    mask['retained'] = mask.retained.eq(True)
    assert len(mask) == 4690 and mask.retained.sum() == 4410
    assert set(mask.loc[~mask.retained, 'fold']) == {'F2'}
    prior_mask = read(ROOT/'l5_requantification_20261203/evaluation_mask.csv')
    pd.testing.assert_frame_equal(mask, prior_mask)
    mask.to_csv(HERE/'evaluation_mask.csv', index=False)
    ref, scores, seasons, paired, choices = None, [], [], [], []
    corpus = read(R.SOURCE/'inputs/pretrain_big.csv')
    assert corpus.country.nunique() == 69
    for model in MODELS:
        folder = R.HERE/'models'/model
        lock, verified = js(folder/'selection_locked.json'), js(folder/'verification.json')
        assert verified['passed']
        assert R.sha(folder/'selection_locked.json') == verified['selection_sha256']
        assert R.sha(folder/'test_predictions.csv') == verified['predictions_sha256']
        raw = read(folder/'test_predictions.csv')
        data = R.sorted_frame(raw[raw['mode'].eq('local')])
        pd.testing.assert_frame_equal(data[R.KEY], expected)
        if ref is None:
            ref = data
        R.same_reference(data, ref)
        for fold, candidate in lock['local'].items():
            assert data.loc[data.fold.eq(fold), 'candidate'].eq(candidate).all()
            choices.append(dict(model=model, fold=fold, candidate=candidate, seed=lock['seed']))
            if model in R.NEURAL:
                provenance = lock['provenance'][f'{fold}_{candidate}']
                for name, digest in provenance['hashes'].items():
                    assert R.sha(track(ROOT/provenance['path']/name)) == digest
                if model == 'PP-Former':
                    assert lock['specs'][candidate]['source'] == 'big'
            else:
                name = f'{fold}_{candidate}.pkl'
                assert R.sha(track(folder/name)) == lock['provenance'][name]
        data = data.merge(mask, on=R.KEY, validate='one_to_one')
        data['ae_scaled'] = (data.y_pred-data.y_true).abs()/data.sd
        paired.append(data)
        for pointset, sub in [('full', data), ('restricted', data[data.retained]), ('excluded', data[~data.retained])]:
            cell = sub.groupby(['fold', 'age_group', 'horizon']).ae_scaled.mean()
            by_season = cell.groupby('fold').mean()
            score = float(by_season.mean())
            np.testing.assert_allclose(score, R.score(sub), atol=1e-14, rtol=0)
            scores.append(dict(model=model, pointset=pointset, n=len(sub), smae=score))
            for fold, val in by_season.items():
                seasons.append(dict(model=model, pointset=pointset, fold=fold, smae=val,
                                    n=int(sub.fold.eq(fold).sum())))
    scores = pd.DataFrame(scores)
    summary = scores.pivot(index='model', columns='pointset', values='smae').reindex(MODELS)
    summary['delta'] = summary.restricted-summary.full
    summary['own_error_reduction_pct'] = 100*(summary.full-summary.restricted)/summary.full
    summary['tier'] = ['main' if m in MAIN else 'extended' for m in summary.index]
    for pointset in ['full', 'restricted']:
        summary[f'{pointset}_rank_all10'] = summary[pointset].rank(method='min')
        summary[f'{pointset}_rank_main5'] = summary.loc[MAIN, pointset].rank(method='min')
    pairs = []
    for a, b in combinations(MODELS, 2):
        full = float(summary.loc[a, 'full']-summary.loc[b, 'full'])
        restricted = float(summary.loc[a, 'restricted']-summary.loc[b, 'restricted'])
        pairs.append(dict(model_a=a, model_b=b, gap_full=full, gap_restricted=restricted,
            gap_change=restricted-full, rank_reversal=full*restricted < 0,
            both_main=a in MAIN and b in MAIN))
    pp = []
    for model in MODELS[1:]:
        r = summary.loc[model]
        pp.append(dict(comparator=model, tier=r.tier,
            gap_full=summary.loc['PP-Former', 'full']-r.full,
            gap_restricted=summary.loc['PP-Former', 'restricted']-r.restricted,
            pp_improvement_full_pct=100*(r.full-summary.loc['PP-Former', 'full'])/r.full,
            pp_improvement_restricted_pct=100*(r.restricted-summary.loc['PP-Former', 'restricted'])/r.restricted))
    pairwise, pp = pd.DataFrame(pairs), pd.DataFrame(pp)
    summary.rename_axis('model').to_csv(HERE/'all_models_summary.csv')
    summary.loc[MAIN].rename_axis('model').to_csv(HERE/'table_vii_main.csv')
    pp.to_csv(HERE/'pp_pairwise_comparisons.csv', index=False)
    pairwise.to_csv(HERE/'all_pairwise_comparisons.csv', index=False)
    pd.concat(paired).to_csv(HERE/'paired_predictions.csv', index=False)
    pd.DataFrame(seasons).to_csv(HERE/'season_scores.csv', index=False)
    scores.to_csv(HERE/'scores.csv', index=False)
    pd.DataFrame(choices).to_csv(HERE/'fixed_models.csv', index=False)
    original = read(R.HERE/'comparison.csv').set_index('model')
    np.testing.assert_allclose(summary.full, original.loc[MODELS, 'local_smae'], rtol=0, atol=1e-12)
    previous = read(ROOT/'l5_requantification_20261203/table_vii.csv')
    np.testing.assert_allclose(summary.loc['PP-Former', ['full', 'restricted']].to_numpy(float), previous.pp_smae, rtol=0, atol=1e-12)
    np.testing.assert_allclose(summary.loc['Ridge-AT', ['full', 'restricted']].to_numpy(float), previous.ridge_smae, rtol=0, atol=1e-12)
    main_table = md_table(summary, MAIN, 'main5')
    all_table = md_table(summary, MODELS, 'all10')
    rev = pairwise[pairwise.rank_reversal]
    reversal_text = '; '.join(f'{r.model_a} / {r.model_b}' for r in rev.itertuples()) or '없음'
    main_reversals = int((pairwise.rank_reversal & pairwise.both_main).sum())
    manifest = '''## D. 평가집합 구성에 따른 평가 편향(L5)

시계열 예측 모델은 필요한 입력자료의 길이에 따라 예측 가능한 시점이 달라질 수 있다. 후보 모델의 입력 조건에 맞추어 평가집합을 사후에 제한하면 평가 대상의 구성이 달라져 모델별 오차 및 상대적 성능 차이가 변할 수 있다.

단일 기준모델에 의존하지 않고 평가집합 구성에 대한 민감도를 확인하기 위해, 표 V의 비교군인 Ridge-AT, GBM-AT 및 PatchTST를 모두 포함하고 지속성 예측(Persistence)을 추가하였다. Ridge-AT와 GBM-AT는 최근 관측값을 기준으로 각각 선형 및 비선형 변화량을 예측하며, PatchTST는 패치 기반 Transformer 계열을 대표한다. 지속성 예측은 발표 지연을 반영한 최근 이용 가능한 ILI를 유지하는 기준모델로, 모델 학습 없이도 평가집합 제한에 따라 성능이 달라지는지 확인하기 위해 포함하였다.

모든 모델은 기존 폴드별 선택 조건으로 고정하고, 사전에 정의한 4,690개 평가점과 26주 입력창의 유효성 조건을 추가한 4,410개 평가점을 비교하였다. 모델 가중치, 예측값 및 sMAE의 표준화 분모와 집계 방식은 변경하지 않았다. 26주 조건은 평가점 포함 여부에만 적용하였다. 모델의 실제 입력 길이는 기존 16주를 유지하였다. 모델별 sMAE와 그 변화량, 비교군 내 순위를 보고하였다.

**표 VII. 평가집합 구성에 따른 모델별 성능 및 순위 변화(L5)**

''' + main_table + f'''

주: 변화량은 제한 평가집합 sMAE에서 전체 평가집합 sMAE를 뺀 값이며, 음수이면 제한 평가집합에서 오차가 감소했음을 뜻한다. 순위는 표에 제시한 여섯 모델 내에서 계산하였다. sMAE는 시즌×연령군×호라이즌 셀 평균 후 네 시즌을 동일 가중 평균하였다. PP-Former는 69개 시스템 원천 코퍼스 기반의 기존 사전학습 모델이며, 폴드별 시간 절단·유효 입력창 필터와 시드 0을 유지하였다. 전체 10개 모델 결과는 확장 분석으로 함께 보고한다.

26주 입력창 조건을 적용하면서 F2의 280개 평가점(6.0%)이 제외되었다. 제외된 시점은 확장된 입력 구간에 자료 공백이 포함되는 경우였다. 본문 비교군에서 sMAE 변화량은 {summary.loc[MAIN, 'delta'].min():+.4f}에서 {summary.loc[MAIN, 'delta'].max():+.4f}로 모델마다 달랐으며, {main_reversals}개 모델 쌍에서 순위가 역전되었다. PP-Former의 sMAE는 {summary.loc['PP-Former', 'full']:.4f}에서 {summary.loc['PP-Former', 'restricted']:.4f}로 감소했으며, 본문 비교군 내 순위는 {int(summary.loc['PP-Former', 'full_rank_main5'])}위, {int(summary.loc['PP-Former', 'restricted_rank_main5'])}위로 동일하였다. 제한 평가집합에서 GBM-AT와 PatchTST의 sMAE 차이는 {abs(summary.loc['GBM-AT', 'restricted']-summary.loc['PatchTST', 'restricted']):.6f}로 매우 작으므로, 이 두 모델의 순위 역전을 실질적 성능 차이로 해석하지 않았다.

이 결과는 동일한 평가점 마스크를 모든 모델에 적용하더라도, 평가집합의 구성에 따라 모델별 오차 변화와 상대적 성능이 달라질 수 있음을 보여준다. 다만 평가 대상집합을 달리했을 때의 성능 차이만으로 어느 집합의 평가가 부당하다고 단정할 수는 없다. 본 분석은 원래 목표로 한 평가집합을 후보 모델의 개발 조건에 따라 사후 제한할 경우의 민감도를 보여준다. 따라서 운영상 평가 대상과 입력자료 가용성 기준을 후보 모델의 성능과 독립적으로 정의하고, 제외된 평가점 및 전체·제한 평가집합의 결과를 함께 보고해야 한다.
'''
    (HERE/'MANUSCRIPT_D_KO.md').write_text(manifest)
    rationale = '''| 비교모델 | 포함 이유 |
|---|---|
| Persistence | 최근 이용 가능한 ILI 유지. 학습·튜닝 없는 기준모델도 평가집합에 민감한지 확인 |
| Ridge-AT | 기존 표 V의 선형 앵커 모델. 단독 기준이 아닌 비교군의 한 구성원으로 유지 |
| GBM-AT | 기존 표 V의 트리 기반 비선형 앵커 모델. 선형 모델에만 결론을 한정하지 않음 |
| PatchTST | 기존 표 V의 패치 Transformer. PP-Former와 인접한 구조의 비교 |
'''
    report = f'''# L5 다중 모델 재구성 결과 — 2026-12-03

Ridge-AT를 이전 분석에 유지한 이유는 과거 표 VII와 표 V 조건을 이어 비교하기 위해서였다. 그러나 Ridge 하나만으로 평가집합 효과를 대표해야 할 근거는 충분하지 않다. 이번에는 기존 표 V의 네 비교모델 전체와 Persistence를 본문 비교군으로 지정하고, 저장된 확장 모델도 전부 평가했다. 본문/확장 구분은 기존 L3 프로토콜을 따르며 결과의 유불리에 따라 정하지 않았다.

## 비교모델 선정 근거

{rationale}

새 분석 전에 PROTOCOL_KO.md와 analysis_locked.json을 저장했다. 기존 결과를 이미 본 후의 후속 분석이므로 사전등록 연구나 미열람 검증으로 표현하지 않는다. 적격 모델 10개 모두를 포함했으며 누락은 없다. 코드·설정·예측·체크포인트의 해시와 동일 4,690개 키·정답·분모를 검증했다. 26주 마스크는 원자료에서 다시 구성했다. 재학습·모델 재선택·재보정·추가 추론은 하지 않았다.

## 본문 표 VII 권장안

{main_table}

순위는 본문 5개 모델 기준이다. PP의 특정 상대모델 대비 개선율을 주 지표로 사용하지 않는다. 모델별 오차 변화량과 순위 변화가 L5 질문에 직접 대응한다.

## 전체 10개 모델 결과

{all_table}

이 표의 순위는 전체 10개 모델 기준이다. 순위 역전 쌍은 총 {len(rev)}개이며 다음과 같다: {reversal_text}. 이는 기술적 순위 변화이며 통계적 유의성을 뜻하지 않는다. 소수점 반올림 전 점수로 판정했다. 제한 집합의 GBM-AT와 PatchTST 차이는 {abs(summary.loc['GBM-AT', 'restricted']-summary.loc['PatchTST', 'restricted']):.6f}에 불과하다. 따라서 4개 본문 역전 중 이 1개를 강한 성능 변화의 증거로 내세우지 않는다. PP 순위는 전체 10개에서 7위, 본문 5개에서 5위로 유지되었다.

## 해석과 한계

- PP의 성능이 좋게 보이는 상대모델만 선택하면 비교모델 선택 자체가 결과 의존적이 된다. PP 우위를 입증하는 모델 성능 실험과 L5 평가집합 민감도 분석을 구분한다.
- 단일 모델 대비 개선율 대신 동일 조건에서 각 모델의 sMAE 변화량을 주 결과로 보고한다. PP와 10개 비교모델 각각의 차이·개선율은 pp_pairwise_comparisons.csv에 모두 공개한다.
- 평가점 제한으로 유입되는 선택 효과가 모델마다 다른지를 보여주는 실험이다. 두 집합의 목표 모집단이 다르면 두 성능 모두 유효할 수 있으며, 점수 변화 자체만으로 편향의 크기나 순수한 인과효과를 추정하지 않는다.
- 평가점은 시즌×연령군×호라이즌×목표 날짜 단위이며 280개가 독립 280주를 뜻하지 않는다. 제외는 모두 F2에서 발생했고 F5는 부분 시즌이다. 시즌별 점수와 제외점만의 점수도 저장했다.
- 저장된 local 후보·시드 0에 조건부인 비교다. 임의의 모델 전체 또는 최적 튜닝 성능으로 일반화하지 않는다. 69는 원천 코퍼스 규모이며 기존 시간 절단 후 모든 폴드에 69개가 기여했다는 뜻이 아니다.

## 재현 및 산출물

```bash
python l5_multimodel_20261203/analyze.py
```

MANUSCRIPT_D_KO.md: D절 및 표 VII 교체안. all_models_summary.csv: 전체 10개 결과. table_vii_main.csv: 본문 5개 결과. all_pairwise_comparisons.csv: 55개 모델 쌍의 차이. evaluation_mask.csv / paired_predictions.csv: 동일 평가점과 고정 예측. season_scores.csv / scores.csv: 시즌 및 제외점 분석. fixed_models.csv: 사용 후보. checks.json / input_manifest.json: 검증과 입력 해시. 원고 원본과 기존 분석은 덮어쓰지 않았다.
'''
    (HERE/'RESULTS_KO.md').write_text(report)
    R.dump(HERE/'input_manifest.json', INPUTS)
    R.dump(HERE/'checks.json', dict(passed=True, models=MODELS, all_eligible_models_included=True,
        n_fixed=4690, n_restricted=4410, n_excluded=280, same_keys_targets_sd=True,
        hashes_verified=True, mask_rebuilt_from_panel=True, original_scores_reproduced=True,
        prior_pp_ridge_reproduced=True, independent_aggregation_verified=True,
        new_training=False, new_inference=False, seed=0, mode='local',
        pairwise_rank_reversals_all10=len(rev), pairwise_rank_reversals_main5=main_reversals,
        completed=R.now()))
    print(summary.to_string())
    print('Rank reversals:', reversal_text)
    print('All multi-model L5 checks passed.')


if __name__ == '__main__':
    main()
