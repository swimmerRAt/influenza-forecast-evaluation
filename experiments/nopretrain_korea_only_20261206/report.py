"""Score the Korean-only no-pretraining arm with the matched-protocol rules."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATCHED = ROOT/'matched_protocol_20261205'
sys.path.insert(0, str(MATCHED))
from common import KEY, score, ensemble, sha, js, dump, now  # noqa: E402
import report as R  # noqa: E402
import phase_analysis as P  # noqa: E402
import pandas as pd  # noqa: E402


def load():
    lock = js(HERE/'selection_locked.json')
    assert lock['test_scoring_before_lock'] is False
    parts = []
    for s in lock['selections']:
        paths = []
        for m in s['members']:
            p = HERE/'jobs'/m
            assert sha(p/'predictions.csv') == js(p/'evaluation_complete.json')['sha256']
            assert js(p/'complete.json')['job']['spec']['source'] is None
            assert js(p/'complete.json')['job']['spec']['joint'] is False
            assert not (p/'pretrained.pt').exists()
            assert all(ph.get('phase', 'finetune') == 'finetune' for ph in js(p/'complete.json')['phases'])
            paths.append(p/'predictions.csv')
        d = ensemble(paths)
        d['model'] = 'PP-Former'
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    base = R.baseline()
    b = base[base.model.eq('PP-Former')].sort_values(KEY).reset_index(drop=True)
    a = d.sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[KEY], b[KEY])
    pd.testing.assert_frame_equal(a[['y_true', 'sd']], b[['y_true', 'sd']], atol=1e-10, rtol=0, check_exact=False)
    return a, b


def main():
    new, full = load()
    full_raw = score(full[full.split.eq('test')])
    assert abs(full_raw-0.537905581409025) < 1e-12
    raw = score(new[new.split.eq('test')])
    cal, k = R.calibrated(new)
    full_cal, _ = R.calibrated(full)
    k.to_csv(HERE/'calibration.csv', index=False)
    new.to_csv(HERE/'predictions_ensemble.csv', index=False)

    ctx = pd.read_csv(MATCHED/'summary/phase_context.csv')
    t = new[new.split.eq('test')][KEY+['y_pred']]
    f = full[full.split.eq('test')][KEY+['y_true', 'y_pred', 'sd']].rename(columns={'y_pred': 'full_pred'})
    d = t.merge(f, on=KEY, validate='one_to_one').merge(ctx, on=KEY, validate='one_to_one')
    assert len(d) == 4690
    d['full_error'] = (d.full_pred-d.y_true).abs()/d.sd
    d['variant_error'] = (d.y_pred-d.y_true).abs()/d.sd
    d['delta'] = d.variant_error-d.full_error
    ci = P.intervals(d)
    ci['variant'] = 'nopretrain_kr'
    ci.to_csv(HERE/'paired_block_intervals.csv', index=False)
    phases = pd.DataFrame([dict(phase=ph, full_smae=P.macro(s, 'full_error'), variant_smae=P.macro(s, 'variant_error'),
                                delta=P.macro(s, 'delta'))
                           for ph, s in [('all', d)]+[(p, d[d['phase_0.50'].eq(p)]) for p in P.PHASES]])
    phases.to_csv(HERE/'phase_scores.csv', index=False)

    old = pd.read_csv(MATCHED/'summary/ablation_table.csv').set_index('variant')
    oldci = pd.read_csv(MATCHED/'summary/paired_block_intervals.csv')
    sel = js(HERE/'selection_locked.json')['selections']
    table = pd.DataFrame([
        dict(variant='full', smae_raw=full_raw, smae_calibrated=score(full_cal)),
        dict(variant='nopretrain_kr', smae_raw=raw, smae_calibrated=score(cal)),
        dict(variant='nopretrain_previous', smae_raw=old.loc['nopretrain', 'smae_raw'],
             smae_calibrated=old.loc['nopretrain', 'smae_calibrated'])])
    table['delta_raw'] = table.smae_raw-full_raw
    table.to_csv(HERE/'table.csv', index=False)
    assert abs(table.smae_calibrated[0]-old.loc['full', 'smae_calibrated']) < 1e-12

    c4 = ci[(ci.phase == 'all') & (ci.block_weeks == 4)].iloc[0]
    c8 = ci[(ci.phase == 'all') & (ci.block_weeks == 8)].iloc[0]
    rows = '\n'.join(f'| {s["fold"]} | {s["choice"]} | {len(s["members"])} | {s["val_smae"]:.4f} |' for s in sel)
    ph = '\n'.join(f'| {r.phase} | {r.full_smae:.4f} | {r.variant_smae:.4f} | {r.delta:+.4f} |' for r in phases.itertuples())
    (HERE/'RESULTS_KO.md').write_text(f'''# 사전학습 단계 제거: 해외 자료 완전 배제 재실험

{now()} 생성. 기준 행은 matched_protocol_20261205의 최종 PP-Former 예측과 동일하다.

| 실험 조건 | 보정 전 sMAE | 기준 대비 증가량 | 보정 후 sMAE |
|---|---:|---:|---:|
| 전체 구성요소 적용 | {full_raw:.4f} | — | {score(full_cal):.4f} |
| 사전학습 단계 제거(해외 자료 완전 배제, 본 실험) | {raw:.4f} | {raw-full_raw:+.4f} | {score(cal):.4f} |
| (이전) 사전학습 제거, 공동 미세조정 해외 자료 유지 | {old.loc["nopretrain", "smae_raw"]:.4f} | {old.loc["nopretrain", "delta_raw"]:+.4f} | {old.loc["nopretrain", "smae_calibrated"]:.4f} |

쌍체 원점 블록 부트스트랩(2,000회, 증가량 = 본 실험 − 전체): 4주 [{c4.lower95:+.4f}, {c4.upper95:+.4f}], 8주 [{c8.lower95:+.4f}, {c8.upper95:+.4f}].

## 설계

- 외부 사전학습, backbone 고정 적응, 공동 미세조정의 해외 창을 모두 제거했다. spec.source=None, spec.joint=False로 고정 엔진이 해외 파일을 열지 않으며, 작업 프로세스에서 pretrain_* 파일 접근을 차단했다. 그룹 수는 한국 7개 연령군뿐이다.
- 해외 자료를 빼면 기존 8후보는 서로 다른 2개 설정으로 축약된다(c0≡c1≡c2≡c3, c4≡c5≡c6≡c7). 두 설정을 폴드별 5시드(0–4)씩 학습하고, 검증 sMAE로 단일 설정 5개, 두 설정 10개 앙상블 중 하나를 폴드별로 선택했다. 총 40회 학습이다. 원 절차의 8후보 시드0 탐색은 중복 설정이므로 생략했다.
- 입력 15변수는 모두 한국 자료다. 시험 4,690점·정답·분모·보정 규칙(보정자료 배수 0.80–1.40)은 기존 제거 실험과 동일하다.

## 폴드별 선택(검증 기반, 시험 확인 전 잠금)

| 폴드 | 선택 | 구성원 | 검증 sMAE |
|---|---|---:|---:|
{rows}

## 유행 단계별(보정 전)

| 단계 | 전체 모델 | 본 실험 | 차이 |
|---|---:|---:|---:|
{ph}

새 학습은 CUDA 결정론을 강제하지 않은 기존 엔진을 사용하므로 같은 시드라도 학습 변동이 포함된다. 구간은 학습된 모델과 네 시즌에 조건부인 점별 구간이다.
''')
    dump(HERE/'report_checks.json', dict(passed=True, n_test=4690, baseline_raw_matched=True,
         calibrated_baseline_matched=True, no_foreign_data=True, completed=now()))
    print(table.to_string())
    print(ci[ci.phase == 'all'].to_string())


if __name__ == '__main__':
    main()
