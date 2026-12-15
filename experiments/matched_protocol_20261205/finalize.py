"""Assemble manuscript-ready results and independently audit saved summaries."""
from common import *
OUT=HERE/'summary'

def main():
    l2=pd.read_csv(OUT/'l2_table.csv');l3=pd.read_csv(OUT/'l3_table.csv')
    ab=pd.read_csv(OUT/'ablation_table.csv').set_index('variant')
    l4=pd.read_csv(HERE/'l4/summary.csv').set_index('mode')
    token=pd.read_csv(OUT/'token_phase_summary.csv').set_index('phase')
    phase=pd.read_csv(OUT/'phase_scores.csv');ci=pd.read_csv(OUT/'paired_block_intervals.csv')
    old=pd.read_csv(SOURCE/'summary/comparison.csv').set_index('model')
    for r in l2.itertuples():np.testing.assert_allclose(r.lag1,old.loc[r.model,'smae_raw'],atol=1e-12,rtol=0)
    for r in l3.itertuples():
        if r.model in MODELS:np.testing.assert_allclose(r.local,old.loc[r.model,'smae_raw'],atol=1e-12,rtol=0)
    np.testing.assert_allclose(ab.loc['full','smae_raw'],old.loc['PP-Former','smae_raw'],atol=1e-12,rtol=0)
    for filename,groupcol in [('l2_predictions.csv','model'),('l3_predictions.csv','model'),('ablation_predictions.csv','variant')]:
        d=pd.read_csv(OUT/filename);d=d[d.split.eq('test')]
        assert d.groupby(groupcol).size().eq(4690).all()
        assert not d.duplicated([groupcol]+KEY).any()
        for name,g in d.groupby(groupcol):
            # Direct nested loops verify the pandas aggregation independently.
            fs=[]
            for _,fg in g.groupby('fold'):
                cells=[]
                for _,cell in fg.groupby(['age_group','horizon']):
                    cells.append(sum(abs(r.y_pred-r.y_true)/r.sd for r in cell.itertuples())/len(cell))
                fs.append(sum(cells)/len(cells))
            observed=sum(fs)/len(fs)
            if groupcol=='variant':target=ab.loc[name,'smae_raw']
            else:target=(l2.set_index('model').loc[name,'no_lag'] if filename.startswith('l2') else l3.set_index('model').loc[name,'pooled'])
            np.testing.assert_allclose(observed,target,rtol=0,atol=1e-12)
    for f in ['controls.json','source_cohort_checks.json','bootstrap_controls.json',
              'l4/checks.json','summary/token_checks.json','summary/phase_checks.json']:
        assert js(HERE/f)['passed']
    reference=js(HERE/'reference_reproduction.json')
    assert reference['same_job_config_modelconfig_scaler_and_source_split']
    assert reference['final_checkpoint_inference_reproduced']
    for path,digest in js(HERE/'manifest.json')['hashes'].items():assert sha(ROOT/path)==digest
    descriptions=[]
    for arm in ['noanchor','nopeak','singlescale','nopretrain']:
        v=ab.loc[arm,'relative_error_increase_pct'];label={'noanchor':'앵커링 제거','nopeak':'정점 경로 제거','singlescale':'단일척도 대체','nopretrain':'사전학습 제거'}[arm]
        descriptions.append(f'{label}: 전체 모델 대비 오차 {abs(v):.2f}% {"증가" if v>=0 else "감소"}')
    selection_supported=True
    for arm in ['random','level']:
        g=ci[(ci.variant==arm)&ci.phase.eq('all')]
        selection_supported &= len(g)==2 and g.sufficient.all() and g.lower95.gt(0).all()
    contribution=('증가량 기반 선택은 두 대체 방식보다 낮은 오차를 보였고 두 블록 길이의 점별 구간에서 차이가 확인되었다. 다중비교를 통제한 확증이나 독립 검증으로 확대하지 않는다.'
                  if selection_supported else '증가량 기반 토큰 선택을 통해 상승 구간의 표현을 보존하도록 설계했으며, 그 선택 양상과 대체 방식 대비 성능을 분석하였다. 증가량 선택이 모든 대체 방식보다 우월하다는 주장은 하지 않는다.')
    pp=l2.set_index('model').loc['PP-Former'];l3pp=l3.set_index('model').loc['PP-Former']
    l4diff=l4.loc['pooled','fpr']-l4.loc['pooled_exclude_test','fpr']
    l4sd=l4.loc['pooled','fpr_sd']-l4.loc['pooled_exclude_test','fpr_sd']
    summary=f'''# 최종 모델 기준 재실험 결과 — 2026-12-05 요청

L2·L3·L4, 6개 제거/대체 조건, 유행 단계별 오차 및 실제 토큰 선택을 재산출하였다. VIII절의 기준 예측과 L5는 유지했다. 모든 기준 행은 기존 최종 예측에서 재계산하고 수치 일치를 검증했다.

## 종합표의 교체 내용

| 항목 | 새 결과 |
|---|---|
| L2 | PP의 지연 미반영 sMAE {pp.no_lag:.5f}, 1주 지연 {pp.lag1:.5f}; 반영−미반영 {pp.lag1_minus_no_lag:+.5f} |
| L3 | PP의 폴드별 {l3pp.local:.5f}, 통합 단일 설정 {l3pp.pooled:.5f}; 통합−폴드별 {l3pp.delta:+.5f} |
| L4 | 평가 시즌 제외→포함 시 평균 FPR 변화 {l4diff:+.6f}, FPR 표본 SD 변화 {l4sd:+.6f} |
| L5 | 기존 최종 모델 재산출 유지: 본문 6개 중 4개 모델의 순위 변화, PP 1→1 |

## VIII.D 백분율 및 기여 문장

'''+ '\n'.join('- '+v for v in descriptions)+f'''

서론 셋째 기여/선택 규칙 해석 권장: {contribution}

최종 모델의 최근4개 토큰 선택 비율: 상승기 {token.loc['rising','recent_pct']:.2f}%, 안정기 {token.loc['stable','recent_pct']:.2f}%, 하강기 {token.loc['falling','recent_pct']:.2f}%. 실제 체크포인트로 재계산했다.

## 적용 범위와 남는 한계

- 이 작업은 기존 VIII절의 후향적 분할을 유지한 모델 구성 일치 작업이다. F2 분할과 외부 사전학습 cutoff의 기존 시간적 한계를 해결한 전향적 검증은 아니다.
- 기준 모델의 새 학습은 같은 시드에서도 기존 학습과 수치적으로 일치하지 않았다. 이 실패를 reference_reproduction.json에 남겼다. job·구조·학습설정·scaler·외부 분할은 같았고, 저장된 최종 체크포인트의 GPU 추론은 원 예측과 일치했다. 새 학습 변동을 구성요소의 순수한 결정론적 효과로 해석하지 않는다.
- 제거 모델에도 R3 탐색·앙상블 선택을 다시 적용했으므로 학습된 전체 절차의 차이다. 기준행을 원하는 값으로 만들기 위해 시험 결과로 재선택하지 않았다.
- L3의 통합 선택과 L4의 통합 보정은 자료량·구성·정보 노출을 함께 바꾼다. 평가 시즌 제외 조건도 모든 미래 정보 경로를 차단하지 않는다.
- 여러 모델 비교의 블록 구간은 관측한 네 시즌과 학습된 모델에 조건부인 점별 구간이다. 새 시즌 일반화, 시드 재학습 변동, 다중비교를 포괄하지 않는다.

## 상세 결과

- [L2](summary/L2_KO.md), [L3](summary/L3_KO.md), [L4](l4/RESULTS_KO.md)
- [제거·대체](summary/ABLATIONS_KO.md), [단계 분석](summary/PHASE_KO.md), [토큰 선택](summary/TOKENS_KO.md)
- [통합 원고 교체안](MANUSCRIPT_REPLACEMENT_KO.md), [최종 검증](final_checks.json)
'''
    (HERE/'RESULTS_KO.md').write_text(summary)
    parts=['# 원고 교체용 결과 모음\n\n표 번호가 V절과 VIII절에서 중복되므로 최종 편집 시 전체 번호를 다시 부여한다.\n']
    for path in [OUT/'L2_KO.md',OUT/'L3_KO.md',HERE/'l4/RESULTS_KO.md',OUT/'ABLATIONS_KO.md',OUT/'PHASE_KO.md',OUT/'TOKENS_KO.md']:
        parts.append(path.read_text())
    parts.append('## 종합 해석 및 한계\n\n'+summary.split('## 적용 범위와 남는 한계\n\n')[1].split('## 상세 결과')[0])
    (HERE/'MANUSCRIPT_REPLACEMENT_KO.md').write_text('\n\n'.join(parts))
    dump(HERE/'final_checks.json',dict(passed=True,baseline_values_matched=True,independent_score_recalculation=True,
        fixed_4690_keys=True,original_code_hashes_verified=True,l4_and_tokens_verified=True,
        exact_retraining_reproduction=False,limitation_recorded=True,completed=now()))
    dump(HERE/'output_manifest.json',{str(p.relative_to(HERE)):sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    dump(HERE/'status.json',dict(state='complete',updated=now(),final_checks='final_checks.json',report='RESULTS_KO.md',
         exact_retraining_reproduction=False,known_limitations='RESULTS_KO.md'))
    dump(HERE/'report_status.json',dict(state='complete',updated=now(),l3_report_complete=True,
         final_checks='final_checks.json',report='RESULTS_KO.md'))
    print('All requested experiments and reporting completed.')

if __name__=='__main__':main()
