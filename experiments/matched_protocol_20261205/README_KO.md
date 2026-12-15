# 최종 모델 기준 대조 실험

사용자 요청: L2·L3·L4 및 제거·대체/단계·토큰 분석을 VIII절 최종 모델 절차에 맞춘다.

- 설계: [PROTOCOL_KO.md](PROTOCOL_KO.md)
- 야간 실행 및 L3 주 결과 기준: [OVERNIGHT_KO.md](OVERNIGHT_KO.md)
- 접속 종료 대비 독립 감시: [overnight_status.json](overnight_status.json), [overnight.log](overnight.log)
- GPU 작업 진행: [status.json](status.json), [run.log](run.log)
- CPU 보고서 진행: [report_status.json](report_status.json)
- 완료된 L3: [summary/L3_KO.md](summary/L3_KO.md). 요청한 공통 단일 설정 5시드가 주 결과이며, 통합 앙상블은 보조 결과로 함께 기록했다.
- 완료된 L4: [l4/RESULTS_KO.md](l4/RESULTS_KO.md)
- 완료된 최종 모델 토큰 검증: [summary/TOKENS_KO.md](summary/TOKENS_KO.md)
- 기준 학습 수치 재현 실패와 추론 재현 성공을 구분: [reference_reproduction.json](reference_reproduction.json)

현재 GPU 실행은 GPU당 2개 작업, 총 4개 작업을 병행한다. GPU 재개: `<venv>/bin/python -u matched_protocol_20261205/run.py --slots 0,0,1,1`

CPU 보고서 자동 완료: `<venv>/bin/python -u matched_protocol_20261205/watch_reports.py`

완료 작업은 해시 확인 후 건너뛴다. 다른 사용자의 프로세스에는 개입하지 않는다. 기존 원고와 실험은 수정하지 않는다. 완료 시 RESULTS_KO.md, MANUSCRIPT_REPLACEMENT_KO.md, final_checks.json이 생성되고 status.json이 complete로 바뀐다.
