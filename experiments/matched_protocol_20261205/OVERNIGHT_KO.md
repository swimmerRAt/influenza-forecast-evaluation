# 12월 5일 야간 실행 및 보고 기준

기존 PROTOCOL_KO.md와 manifest.json의 학습 설계·해시는 유지한다. 아래는 보고 우선순위와 접속 종료 대비 실행 보완이다.

- 표 V의 주 결과는 사용자가 요청한 **전 폴드 공통 단일 설정(5시드)**이다. 8후보의 시드0 통합 검증에서 상위2개를 고르고, 두 후보의 5시드 평균 통합 검증으로 하나를 선택한다. 이미 잠근 single_configuration_locked.json을 사용하며 시험 점수로 재선택하지 않는다. 공통 5/10구성원 앙상블 결과도 보조 분석으로 공개한다.
- L2는 최종 PP-Former·PatchTST 구성원을 지연 미반영 조건으로 학습한다. 지연 반영 기준은 기존 최종 예측을 사용한다. Cola-GNN은 제외한다.
- 6개 제거·대체 조건은 각 64회, 총 384회 학습한다. 동일한 8후보, 폴드별 상위2, 시드0–4, 검증 기반 5/10구성원 앙상블 절차를 유지한다. 현재 단계의 status.json total=282는 후보 탐색192회+L2 90회이며, 뒤이어 추가 시드192회가 있다.
- L4와 최종 체크포인트 토큰 분석은 완료되어 있다. 나머지 학습·평가 완료 후 단계별 오차, 백분율, 종합표, 해석 문장과 서론 기여 문장의 교체안을 자동 생성한다.
- overnight.py는 로그인 터미널과 분리된 프로세스로 실행한다. 현재 학습과 보고서 프로세스를 유지하고, 관리 프로세스가 사라지면 남아 있는 worker가 모두 끝난 뒤 완료 파일의 해시를 확인하는 기존 실행기를 재개한다. 명시적 학습·검증 실패를 자동으로 무시하거나 조건을 바꾸지 않는다.
- 중복 실행은 runner.lock 및 overnight.lock으로 방지한다. 다른 사용자의 GPU 프로세스에는 개입하지 않는다. 보고서 상태와 오류는 overnight_status.json, status.json, report_status.json과 각 로그에 기록한다.
- 완료 후 RESULTS_KO.md, MANUSCRIPT_REPLACEMENT_KO.md, final_checks.json이 생성된다. 최종 완료 여부는 status.json의 complete 및 final_checks.json의 passed=true로 판단한다. 12월 6일 아침 완료를 목표로 하되 GPU 공동 사용량과 조기종료 시점에 따라 지연될 수 있다.
- 기준 체크포인트 추론은 재현되었으나 같은 시드의 재학습은 수치적으로 불일치했다. 이 한계와 원 VIII절의 후향적 분할 한계를 결과에 함께 명시한다.

확인 명령:

```bash
cat matched_protocol_20261205/overnight_status.json
tail -30 matched_protocol_20261205/run.log
cat matched_protocol_20261205/RESULTS_KO.md
```
