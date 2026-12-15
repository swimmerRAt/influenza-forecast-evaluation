"""PP-Former (Pretrained Patch Transformer). Re-exports the original implementation in
experiments/korea_six_models_20261123/source/models.py without modification.
The model is built for training by `build_model()` in experiments/korea_six_models_20261123/source/train.py
(16-week input, patch length 4, stride 1, horizons 1-4; the paper runs set
use_revin=False and use_cross_var_attn=False, see README.md)."""
from models import load_pp_former

ModelConfig, PPFormer, patchify = load_pp_former()
PeakAwarePatchTST = PPFormer
__all__ = ['ModelConfig', 'PPFormer', 'PeakAwarePatchTST', 'patchify']
