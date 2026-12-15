"""모델 표시 이름 — 논문 표기와 코드 식별자를 잇는 유일한 지점.

왜 분리하는가
  결과 파일의 family 열은 'peakaware...' 로 이미 2.3GB가 쌓여 있다. 그 문자열을 바꾸면
  기존 결과가 전부 무효가 된다. 그래서 **저장은 기존 키로, 표시는 PP-Former로** 한다.
  논문·보고서에 나가는 이름은 반드시 이 함수를 거친다.
"""
DISPLAY = {
    # --- 제안 모델 계열 ---
    "peakaware":            "PP-Former (base)",
    "peakaware_drop3":      "PP-Former + dropout 0.3",
    "peakaware_d3_amp":     "PP-Former (final)",
    "peakaware_alarm03":    "PP-Former + alarm head 0.3",
    "peakaware_alarm10":    "PP-Former + alarm head 1.0",
    "peakaware_abl_noanchor":  "PP-Former w/o anchored decoding",
    "peakaware_abl_nomulti":   "PP-Former w/o multi-scale embedding",
    "peakaware_abl_nopool":    "PP-Former w/o peak pooling",
    "peakaware_abl_nocross":   "PP-Former w/o cross-variable attention",
    "peakaware_pre":        "PP-Former + multinational pretraining",
    "peakaware_pre_amp":    "PP-Former + pretraining + amplitude aug.",
    # --- 인플루엔자 특화 비교모델 ---
    "timesnet": "TimesNet (authors' implementation)",
    "colagnn":      "Cola-GNN (authors' implementation)",
    "seir_eakf":    "SEIR-EAKF",
    "serfling":     "Serfling harmonic regression",
    "ets":          "Holt-Winters ETS",
    # --- 일반 비교모델 ---
    "dlinear": "DLinear", "nlinear": "NLinear", "lstm": "LSTM", "gru": "GRU",
    "patchtst_vanilla": "PatchTST (unmodified)",
    "ridge": "Ridge", "ridge_anchor": "Ridge (anchored)",
    "ridge_anchor_tuned": "Ridge (anchored, tuned)",
    "lightgbm": "LightGBM", "lightgbm_anchor": "LightGBM (anchored)",
    "lightgbm_tuned": "LightGBM (tuned)",
    "lightgbm_anchor_tuned": "LightGBM (anchored, tuned)",
    "sarima": "Seasonal ARIMA", "persistence": "Persistence", "drift": "Drift",
    "seasonal_naive": "Seasonal naive", "hist_avg": "Historical average",
}
OURS_PREFIX = "PP-Former"


def display(family: str) -> str:
    return DISPLAY.get(family, family)


def is_ours(family: str) -> bool:
    return display(family).startswith(OURS_PREFIX)


def label(model_id: str) -> str:
    """'family / condition' 형태를 표시 이름으로 바꾼다."""
    if " / " not in model_id:
        return display(model_id)
    fam, cond = model_id.split(" / ", 1)
    return f"{display(fam)} [{cond}]" if cond not in ("baseline", "A_mse") else display(fam)
