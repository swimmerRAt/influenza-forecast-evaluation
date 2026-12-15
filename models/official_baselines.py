"""Neural comparison models (PatchTST, TimeMixer, TimeBridge, ModernTCN, iTransformer).
The official implementations are vendored at pinned commits in
experiments/korea_six_models_20261123/vendor/ (commits: official_repositories.json) and wrapped by
experiments/korea_six_models_20261123/adapters.py::Official, re-exported here unchanged."""
from models import load_official

Official = load_official()
NEURAL_COMPARATORS = ['PatchTST', 'TimeMixer', 'TimeBridge', 'ModernTCN', 'iTransformer']
__all__ = ['Official', 'NEURAL_COMPARATORS']
