# 출처

저자 공개 구현을 **수정 없이** 가져왔다.

- 논문: Deng, Wang, Rangwala, Wang, Ning, "Cola-GNN: Cross-location Attention based Graph
  Neural Networks for Long-term ILI Prediction," CIKM 2020. DOI 10.1145/3340531.3411975
- 저장소: https://github.com/amy-deng/colagnn
- 받은 날짜: 2026-09-22

`models.py` / `layers.py` / `utils.py` 는 저자 파일 그대로다. 모델 정의를 고치지 않았다.
우리 쪽에서 한 일은 `src/colagnn_run.py` 에서 **우리 폴드·우리 발표지연 프로토콜**로
자료를 만들어 저자 모델에 넣은 것뿐이다.

저자 기본 하이퍼파라미터를 그대로 쓴다.
  window 20, n_hidden 20, k 10, dropout 0.2, rnn_model RNN, n_layer 1, bi False,
  Adam lr 1e-3, weight_decay 5e-4, L1 손실, 배치 32

## 환경 호환성 수정 (모델과 무관)

`utils.py` 한 줄만 고쳤다. scipy 1.8에서 경로가 바뀌어 import가 실패했다.

```
- from scipy.sparse.linalg.eigen.arpack import eigsh
+ from scipy.sparse.linalg import eigsh
```

`eigsh`는 cola_gnn 경로에서 쓰이지 않는다. 모델 계산에는 영향이 없다.
