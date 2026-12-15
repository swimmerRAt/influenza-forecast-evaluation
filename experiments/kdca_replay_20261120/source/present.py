"""Create manuscript-ready Korean/English text, one table, Word and LaTeX."""
from pathlib import Path
import json
import html
import zipfile
from xml.sax.saxutils import escape
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'deliverables'
RES=ROOT/'results'
LABEL={'blocked':'PP-Former','dlinear':'DLinear','gbm':'GBM-AT','persistence':'Persistence'}
ORDER=['blocked','dlinear','gbm','persistence']

def paragraph(text,bold=False,size=21):
    line=276 if size>=21 else 240
    return f'<w:p><w:pPr><w:spacing w:after="80" w:line="{line}" w:lineRule="auto"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Liberation Serif" w:hAnsi="Liberation Serif" w:eastAsia="NanumGothic"/>'+('<w:b/>' if bold else '')+f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr><w:t xml:space="preserve">'+escape(text)+'</w:t></w:r></w:p>'

def docx(path,blocks):
    body=''
    for kind,data in blocks:
        if kind=='title':body+=paragraph(data,True,27)
        elif kind=='caption':body+=paragraph(data,True,19)
        elif kind=='note':body+=paragraph(data,False,18)
        elif kind=='p':body+=paragraph(data)
        elif kind=='table':
            body+='<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders><w:top w:val="single" w:sz="8"/><w:bottom w:val="single" w:sz="8"/><w:insideH w:val="single" w:sz="3" w:color="BFBFBF"/></w:tblBorders></w:tblPr>'
            for ri,row in enumerate(data):
                body+='<w:tr><w:trPr><w:cantSplit/>'+('<w:tblHeader/>' if ri==0 else '')+'</w:trPr>'
                for ci,cell in enumerate(row):
                    body+='<w:tc><w:tcPr><w:tcW w:w="'+('1700' if ci==0 else '1100')+'" w:type="dxa"/>'+('<w:shd w:fill="EEEEEE"/>' if ri==0 else '')+'</w:tcPr>'+paragraph(str(cell),ri==0,18)+'</w:tc>'
                body+='</w:tr>'
            body+='</w:tbl>'
    body+='<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134"/></w:sectPr>'
    document='<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'+body+'</w:body></w:document>'
    content='<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
    rels='<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml',content);z.writestr('_rels/.rels',rels);z.writestr('word/document.xml',document)

def main():
    OUT.mkdir(exist_ok=True)
    assert json.loads((RES/'verification.json').read_text())['all_passed']
    s=pd.read_csv(RES/'scores.csv').set_index(['arm','model'])
    rows=[]
    for m in ORDER:
        rows.append([LABEL[m]]+[f'{s.loc[(a,m),"ae_cal"]:.4f}' for a in ['A','B','C','D','D_same']]+[f'{int(s.loc[("A",m),"rank"])} → {int(s.loc[("D",m),"rank"])}'])
    headers=['모델','A: 기존','B: 날씨 제한','C: 게시일','D: 공표값','D†: 당일 포함','순위 A→D']
    table=pd.DataFrame(rows,columns=headers)
    table.to_csv(OUT/'table_kdca_replay.csv',index=False,encoding='utf-8-sig')
    ko=[
      '감시자료의 일률적 1주 지연 가정을 점검하기 위해 질병관리청 감염병 표본감시 주간소식지 44개 호(2024년 24–52주, 2025년 1–15주)의 게시 기록과 첨부 PDF에서 연령별 ILI를 복원하였다[1–3]. 기존 F4 평가 절기의 24개 연속 예측 시점(월요일 라벨 2024년 10월 28일–2025년 4월 7일), 7개 연령군 및 1–4주 예측기간으로 구성된 672개 공통 평가점을 사용하였다. 발행 시점은 목요일 18시(KST)로 설정하였다. 공개된 게시 기록에서 시각을 확인할 수 없어, 주 분석은 발행일 이전 날짜에 게시된 자료만 허용하였고, 민감도 분석에서는 당일 게시분도 포함하였다. 각 시점에는 그때까지 게시된 가장 최근 공표본의 값을 사용하고, 아직 미공개인 최근 주는 이전 공개값으로 채운 뒤 ILI 파생변수와 예측 기준값을 다시 계산하였다.',
      'PP-Former와 DLinear는 기존 A1 조건의 F4 체크포인트 각각 20개를 고정하여 평균하였으며, GBM-AT는 저장된 하이퍼파라미터와 학습자료로 기존 적합을 재현하였다. 모든 조건에서 모델 가중치, 스케일러, 보정계수, 평가 정답 및 평가점을 동일하게 유지하였다. 기존 조건(A), 완료된 전주 기상자료만 사용하는 조건(B), 여기에 게시일별 ILI 가용성을 적용하되 사후 추출값을 사용하는 조건(C), 같은 가용성에서 보관 공표값을 사용하는 조건(D)을 비교하였다. 기상자료와 WHO FluNet 검출률의 역사적 공개·수정 이력은 복원하지 않았으며, 검출률은 모든 조건에서 기존 1주 지연 가정을 유지하였다.',
      '수집 범위의 중복을 제거한 371개 연령–주차 값 중 2개(2024년 39주, 13–18세 및 50–64세)가 기존 패널보다 각각 0.1 낮았으며, 같은 주차를 반복 수록한 소식지 사이에서는 수치 차이가 관찰되지 않았다. 이 차이가 정정에 따른 것인지 출처 처리 차이인지는 확인되지 않았다. 당일 게시분을 포함해도 24개 발행 시점 중 5개(20.8%)에서는 t−1주 소식지가 아직 게시되지 않아 최신 이용 가능 ILI가 t−2주였다. 당일 게시분을 제외한 규칙에서는 24개 시점 모두 t−2주까지 이용 가능하였다.',
      '표 X와 같이 PP-Former의 보정 sMAE는 A의 0.9180에서 D의 1.0851로 18.2% 증가하였다(짝지어진 차이 0.1671; 4주 블록 bootstrap 95% 구간 0.0317–0.3737). 당일 게시분을 포함한 공표값 조건(D†)에서는 1.0009로 9.0% 증가하였다. C에서 D로 값을 교체한 영향은 네 모델 모두 sMAE 절대차 0.000015 미만으로, 이 기간의 성능 변화는 주로 게시일에 따른 최근 관측의 가용성 제한과 관련되었다. 평균 순위는 모든 조건에서 PP-Former, GBM-AT, DLinear, Persistence 순으로 유지되었다. 다만 D에서 PP-Former와 DLinear의 차이에 대한 95% 구간은 −0.3393–0.0570으로 0을 포함하여, 평균 순위 유지가 통계적 우월성을 입증하지는 않았다.',
      '이 결과는 이미 개발에 사용된 한 절기의 일부 기간에서 수행한 고정 모델 입력 민감도 분석이다. 당일 게시분 포함·제외 결과는 공개시각 불확실성에 대한 두 규칙의 결과이며 실제 운영 오차의 상·하한을 뜻하지 않는다. 또한 현재 보관된 첨부파일이 최초 게시 당시부터 동일했음을 확인하지 못했으므로, 최초 공표본 전체 또는 전향 운영 성능을 재현한 검증으로 해석하지 않는다.'
    ]
    caption='표 X. KDCA 보관 공표자료 기반 회고적 재평가: 동일한 672개 평가점의 보정 sMAE'
    notes='낮을수록 좋다. A: 사후 추출 ILI의 1주 지연과 기준 주 전체 날씨. B: A에서 날씨 4개 채널을 전주까지로 제한. C: B에서 게시일에 맞춰 ILI 가용 주차를 제한하고 사후값 사용. D: C와 같은 가용 주차에서 보관 공표값 사용. D†: D의 당일 게시분 포함 민감도. C와 D의 소수 넷째 자리 값이 같은 것은 반올림에 따른 것이며 실제 차이는 별도 CSV에 보존하였다. 순위는 네 모델 내 순위이며 D†에서도 동일하다. sMAE는 기존 학습 표준편차로 표준화한 연령–예측기간별 MAE를 동등 가중하였다. 신뢰구간은 예측 시점 단위 4주 원형 블록 재표집 2,000회이며 8주 블록 결과도 별도로 제공한다.'
    manifest=json.loads((ROOT/'release_manifest.json').read_text())
    refs=[]
    for i,(year,week) in enumerate([(2024,39),(2025,1),(2025,4)],1):
        r=next(r for r in manifest if r['year']==year and r['week']==week)
        refs.append(f"[{i}] 질병관리청. {r['title']}. 게시일 {r['posted_date']}. {r['url']}")
    blocks=[('title','KDCA 보관 공표자료 기반 회고적 재평가')]+[('p',v) for v in ko[:4]]+[('caption',caption),('table',[headers]+rows),('note',notes),('p',ko[4])]+[('note',v) for v in refs]
    docx(OUT/'KDCA_회고적재평가_소절과표.docx',blocks)
    md='# KDCA 보관 공표자료 기반 회고적 재평가\n\n'+'\n\n'.join(ko[:4])+'\n\n**'+caption+'**\n\n'
    md+='| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'
    for row in rows:md+='| '+' | '.join(row)+' |\n'
    md+='\n'+notes+'\n\n'+ko[4]+'\n\n'+'\n\n'.join(refs)+'\n'
    (OUT/'KDCA_회고적재평가_소절과표.md').write_text(md)
    en=[
      'We reconstructed age-specific ILI inputs from the posting records and attached PDFs of 44 KDCA weekly sentinel-surveillance bulletins (2024 weeks 24–52 and 2025 weeks 1–15). The replay used 24 consecutive origins in the existing F4 development-season evaluation (Monday labels October 28, 2024–April 7, 2025), seven age groups, and horizons of 1–4 weeks, yielding 672 common evaluation points. Forecast issuance was set to Thursday at 18:00 KST. Because the public posting records did not establish clock times, the primary rule admitted only bulletins posted on earlier dates; a sensitivity also admitted same-date postings. For each historical observation, we used its most recent eligible archived publication. Unreleased recent weeks were forward-filled from the latest available value before recomputing ILI-derived features and anchors.',
      'The 20-member PP-Former and DLinear ensembles, scalers, and calibration multipliers were fixed to their existing F4 A1 fits. GBM-AT was reconstructed from its saved hyperparameters and original training-only data, reproducing its archived predictions. Targets and evaluation keys were identical across conditions. We compared the original one-week-delay/full-origin-week-weather condition (A), completed-prior-week weather (B), bulletin-date-restricted ILI availability with retrospective snapshot values (C), and the same availability using archived publication values (D). Historical weather and WHO FluNet release/version histories were not reconstructed; the assumed one-week FluNet delay was held constant.',
      'Among 371 distinct age–week values in the collected archive, two values (ages 13–18 and 50–64 in 2024 week 39) were each 0.1 lower than the retrospective panel; repeated reports of the same week did not differ across collected bulletins. The cause of the two source-version differences was not established. Even when same-date postings were admitted, the preceding week’s bulletin was unavailable at five of 24 origins (20.8%), leaving ILI available through t−2. The earlier-date-only rule left t−2 as the latest available week at all 24 origins.',
      'Calibrated sMAE for PP-Former increased from 0.9180 in A to 1.0851 in D (18.2%; paired difference 0.1671, 95% four-week circular-block bootstrap interval 0.0317–0.3737). Admitting same-date postings gave 1.0009 (9.0% above A). Replacing snapshot values with archived publication values (D versus C) changed sMAE by less than 0.000015 for every model. Mean ranks remained PP-Former, GBM-AT, DLinear, and persistence under every condition. However, the D-condition PP-Former minus DLinear interval, −0.3393 to 0.0570, included zero; preserved mean ranks did not establish superiority.',
      'This is a fixed-model input sensitivity analysis within one previously used development-season interval. Same-date inclusion and exclusion are two rules addressing uncertain posting times, not established bounds on actual operational error. The immutability of currently archived attachments since first publication was not established. Consequently, this partial replay does not reconstruct the complete first-release training and forecasting process or provide prospective operational validation.'
    ]
    eh=['Model','A','B','C','D','D†','Rank A→D']
    ecap='Table X. Calibrated sMAE on 672 matched points under archived KDCA release conditions.'
    enote='Lower is better. A: retrospective ILI with assumed one-week delay and full origin-week weather. B: prior-week weather only. C: B plus earlier-date-only bulletin availability, retaining snapshot values. D: C with archived publication values. D†: D admitting same-date postings. C and D coincide at four displayed decimals; unrounded differences are retained in the accompanying CSV. Ranks are within the four-model set and also hold in D†. The intervals use 2,000 joint resamples of origin weeks with circular four-week blocks; eight-week sensitivity is provided separately.'
    docx(OUT/'KDCA_replay_subsection_table_EN.docx',[('title','Retrospective replay using archived KDCA releases')]+[('p',x) for x in en[:4]]+[('caption',ecap),('table',[eh]+rows),('note',enote),('p',en[4])])
    (OUT/'KDCA_replay_subsection_EN.md').write_text('# Retrospective replay using archived KDCA releases\n\n'+'\n\n'.join(en)+'\n\nSee table_kdca_replay.csv and the Korean document for the table and source records.\n')
    def tex(t):
        return t.replace('%',r'\%').replace('−','$-$').replace('t−2','$t-2$').replace('t−1','$t-1$').replace('–','--').replace('†',r'$^{\dagger}$').replace('→',r'$\rightarrow$')
    latex='\\subsection{Retrospective Replay Using Archived KDCA Releases}\n'+ '\n\n'.join(tex(x) for x in en[:4])+'\n\n\\input{table_kdca_replay}\n\n'+tex(en[4])+'\n'
    (OUT/'subsection_kdca_replay.tex').write_text(latex)
    citekeys=['kdca_replay_w39','kdca_replay_w01','kdca_replay_w04']
    bib=[]
    for key,(year,week) in zip(citekeys,[(2024,39),(2025,1),(2025,4)]):
        r=next(r for r in manifest if r['year']==year and r['week']==week)
        bib.append('@misc{'+key+',\n  author={{Korea Disease Control and Prevention Agency}},\n  title={Weekly Sentinel Surveillance Report, '+str(year)+', Week '+str(week)+'},\n  year={'+str(year)+'},\n  howpublished={\\url{'+r['url']+'}},\n  note={Posted '+r['posted_date']+'; accessed 2026-11-20}\n}')
    (OUT/'references_kdca_replay.bib').write_text('\n\n'.join(bib)+'\n')
    latex=latex.replace('week 1–15).','week 1–15).')
    latex=latex.replace('2025 weeks 1--15).','2025 weeks 1--15)\\cite{'+','.join(citekeys)+'}.')
    (OUT/'subsection_kdca_replay.tex').write_text(latex)
    tab='\\begin{table*}[t]\n\\centering\n\\caption{'+ecap.replace('Table X. ','')+'}\n\\label{tab:kdca_replay}\n\\begin{tabular}{lrrrrrl}\n\\hline\n'+ ' & '.join(tex(h) for h in eh)+' \\\\\n\\hline\n'
    for row in rows:tab+=' & '.join(tex(v) for v in row)+' \\\\\n'
    tab+='\\hline\n\\end{tabular}\n\\par\\smallskip\n\\begin{minipage}{0.98\\textwidth}\\footnotesize\n'+tex(enote)+'\n\\end{minipage}\n\\end{table*}\n'
    (OUT/'table_kdca_replay.tex').write_text(tab)
    report=['# KDCA replay: completed analysis, 2026-11-20','',
      'Deliverables contain one manuscript subsection and one table, in Korean Word/PDF/Markdown and English Word/PDF/LaTeX. Original manuscripts are unchanged.','',
      '## Scope and primary results','',
      '- 44 official PDFs; 371 unique age-week cells, two source discrepancies of 0.1; no within-archive ILI revisions observed.',
      '- 24 origins × 7 ages × 4 horizons = 672 paired points per model/condition; four models, six arms.',
      '- A → D calibrated sMAE: PP-Former 0.917973 → 1.085115; DLinear 1.080644 → 1.195737; GBM-AT 0.951856 → 1.162186; persistence 1.332837 → 1.545193.',
      '- Same-date-inclusive D sensitivity: PP-Former 1.000893, DLinear 1.146848, GBM-AT 1.058557, persistence 1.417184.',
      '- Model mean ranking is unchanged. Paired PP–DLinear/GBM intervals include zero.',
      '- Score changes from archived-versus-snapshot values are tiny; input availability accounts for the larger differences in this interval.','',
      '## Verification','',
      '- 40 frozen neural checkpoints reproduced on the original GPU FP32 settings; maximum absolute SD-scaled prediction discrepancy 1.5602e-6.',
      '- GBM recreated from saved parameters and train-only data; reference predictions reproduced within tolerance.',
      '- Source PDF hashes and all 44 cover-page observation date ranges checked.',
      '- Complete 20-member ensembles, exact common targets/keys, source cutoff checks and independent score recomputation passed.',
      '- Future-observation/later-release perturbations leave admissible earlier-origin tensors unchanged (1e-12 tolerance for CSV round-trip precision); original full-weather positive control changes.',
      '- CPU reproduction probe was rejected at the specified tolerance; final results use GPU reproduction, not relaxed tolerances.','',
      '## Limits','',
      'Posting dates lack verified times; same-day scenarios are not performance bounds. Bulletin posting does not establish earliest publication across all other channels. Attachment first-release immutability is unverified. Weather/FluNet vintages and training histories remain retrospective. This selected interval was already used in development. No new hyperparameter or calibration selection was performed.','',
      '## Reproduction','',
      'Use python. Scripts: source/collect.py, parse_releases.py, replay.py (GPU), summarize.py, verify.py, present.py. Raw official HTML/PDF/text and JSON metadata are retained under raw/. All numeric outputs are under results/. PROTOCOL.md was fixed before error scoring.']
    (ROOT/'README.md').write_text('\n'.join(report)+'\n')
    print('WROTE',OUT)

if __name__=='__main__':main()
