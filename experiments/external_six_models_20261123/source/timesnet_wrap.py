"""TimesNet(저자 공개 구현)을 우리 하네스에 붙인다 (사전등록 D23).

왜 저자 구현인가
  Cola-GNN과 같은 이유다. 최신 시계열 백본을 우리가 다시 짜면
  "베이스라인을 제대로 돌렸느냐"는 반론을 막을 수 없다.
  모델 정의 파일(src/vendor/timesnet)은 **고치지 않고** 그대로 쓴다.

우리가 맞추는 것 (다른 딥러닝 비교모델과 동일)
  · 같은 nested 4분할·같은 폴드·같은 발표 지연(P1b)
  · 같은 스케일러(연령군별 정규화 + anchor)·같은 손실(A_mse)·같은 최적화 설정
  · 같은 조기종료 규칙(검증 시즌 MAE, patience 30)
  · val·cal·test 예측을 모두 저장

입력 형태를 맞추는 방법
  모델은 (B, L, C) 다변량 입력을 받아 (B, H, C)를 낸다.
  우리는 TSLib의 MS(다변량→단변량) 설정과 같이 c_out = C 로 두고 ILI 채널만 꺼낸다.
  달력 정보는 모델의 time-feature 입력 대신 **채널**로 들어간다
  (FEATURES에 week_sin·week_cos가 이미 있다). 다른 비교모델과 조건을 같게 두려는 것이다.
  따라서 time-feature 자리에는 0을 넣는다. TimesNet은 x_mark=None을 저자 코드가
  이미 지원한다.

저자 설정을 그대로 둔 것 (저자 ILI 스크립트 기준)
  TimesNet : e_layers 2, top_k 5, num_kernels 6, embed timeF
  저자 ILI 스크립트는 lookback 36을 전제한다. 우리 lookback은 16이므로
  길이에 직접 묶인 항목 한 개만 두 값으로 두고 **검증 시즌**에서 폴드별로 고른다
  (Ridge·LightGBM에 준 것과 같은 대우. 사후 선택 금지 — test는 보지 않는다).
    TimesNet d_model=d_ff  128                  vs  64(우리 다른 DL 비교모델과 동일 용량)

  저자 ILI 스크립트의 TimesNet d_model=768은 돌리지 않았다. 우리 설정에서 파라미터가
  6.75억 개로 학습 창 약 2천 개의 30만 배이고, 1회 학습에 109분이라 폴드×시드 20회를
  감당할 수 없다. 대신 64·128 두 용량을 두고 검증 시즌에서 고른다.
"""
import sys, time, types
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from dataset import FEATURES
from train import DEVICE

REF = FEATURES.index("ili")
F_IN = len(FEATURES)


def _load_isolated(pkgdir, modname, shadowed):
    """벤더 디렉터리를 sys.path 앞에 두고 modname을 불러온다.

    `shadowed`에 적힌 최상위 이름(예: 'models')은 우리 src의 동명 모듈이 이미
    sys.modules에 올라가 있어 그대로 두면 그쪽이 잡힌다. 잠시 치워 두고 불러온 뒤
    되돌린다. 불러온 모듈 객체는 자기 전역에 필요한 클래스를 직접 들고 있으므로
    이후 동작에 영향이 없다.
    """
    import importlib
    saved = {k: v for k, v in sys.modules.items()
             if any(k == s or k.startswith(s + ".") for s in shadowed)}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(pkgdir))
    try:
        mod = importlib.import_module(modname)
    finally:
        sys.path.remove(str(pkgdir))
        for k in [k for k in sys.modules
                  if any(k == s or k.startswith(s + ".") for s in shadowed)]:
            del sys.modules[k]
        sys.modules.update(saved)
    return mod


_TN = _load_isolated(HERE / "vendor" / "timesnet", "models.TimesNet", ("models", "layers"))


# ------------------------------------------------------------------ TimesNet
class TimesNetWrap(nn.Module):
    def __init__(self, seq_len, pred_len, c_in=F_IN, d_model=64, e_layers=2,
                 top_k=5, num_kernels=6, dropout=0.1, **kw):
        super().__init__()
        cfg = types.SimpleNamespace(
            task_name="short_term_forecast", seq_len=seq_len, label_len=0,
            pred_len=pred_len, e_layers=e_layers, d_model=d_model, d_ff=d_model,
            top_k=top_k, num_kernels=num_kernels, enc_in=c_in, c_out=c_in,
            embed="timeF", freq="w", dropout=dropout)
        self.net = _TN.Model(cfg)
        self.pred_len = pred_len
    def forward(self, x, age=None):                      # (B,L,C) -> (B,H)
        out = self.net.forecast(x, None, None, None)     # (B, L+H, C)
        return out[:, -self.pred_len:, REF]


class TimesNetWide(TimesNetWrap):
    def __init__(self, seq_len, pred_len, c_in=F_IN, **kw):
        super().__init__(seq_len, pred_len, c_in, d_model=128, **kw)




ARCH = {
    "timesnet": TimesNetWrap,       # d_model 64  (우리 DL 비교모델과 동일 용량)
    "timesnet_w": TimesNetWide,     # d_model 128
}


def register():
    """dl_baselines.ARCH 에 등록한다 (loss_zoo·dl_baselines 경로를 그대로 쓰기 위함)."""
    import dl_baselines as DB
    DB.ARCH.update(ARCH)
    return DB
