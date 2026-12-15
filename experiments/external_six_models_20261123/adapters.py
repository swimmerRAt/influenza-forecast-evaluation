"""Thin task adapters around pinned, unmodified author implementations.

One architecture per process: upstream projects use conflicting `models/layers`
module names. MS forecasting supervises only the ILI channel (column zero).
No future measured covariates or targets enter any decoder.
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'dependencies'))


class Official(nn.Module):
    def __init__(self, name, spec, n_features=8):
        super().__init__()
        self.name = name
        self.n_features = n_features
        roots = {
            'PatchTST': ('PatchTST/PatchTST_supervised', 'models/PatchTST.py'),
            'TimeBridge': ('TimeBridge', 'model/TimeBridge.py'),
            'TimeMixer': ('TimeMixer', 'models/TimeMixer.py'),
            'ModernTCN': ('ModernTCN/ModernTCN-Long-term-forecasting', 'models/ModernTCN.py'),
            'iTransformer': ('iTransformer', 'model/iTransformer.py'),
        }
        directory, filename = roots[name]
        root = ROOT / 'vendor' / directory
        # train.py has already imported the local PP model; remove only its
        # import alias, not its live class references.
        for key in list(sys.modules):
            if key.split('.')[0] in ('models', 'layers', 'utils'):
                del sys.modules[key]
        sys.path.insert(0, str(root))
        if (root/'models').is_dir():
            # ModernTCN distributes this directory without __init__.py;
            # otherwise Python finds the unrelated snapshot models.py first.
            package=ModuleType('models')
            package.__path__=[str(root/'models')]
            sys.modules['models']=package
        modspec = importlib.util.spec_from_file_location('author_model', root / filename)
        module = importlib.util.module_from_spec(modspec)
        modspec.loader.exec_module(module)
        d = spec['width']; depth = spec['depth']; drop = spec['dropout']
        config = dict(seq_len=16, label_len=16, pred_len=4, enc_in=n_features,
                      dec_in=n_features, c_out=n_features, d_model=d, d_ff=2*d, n_heads=4,
                      e_layers=depth, d_layers=depth, dropout=drop,
                      fc_dropout=drop, head_dropout=drop, individual=False,
                      patch_len=4, stride=2, padding_patch='end', revin=True,
                      affine=True, subtract_last=False, decomposition=False,
                      kernel_size=7, activation='gelu', embed='timeF', freq='w',
                      output_attention=False, use_norm=1, factor=3,
                      class_strategy='projection', task_name='short_term_forecast',
                      period=4, num_p=2, ia_layers=1, pd_layers=1,
                      ca_layers=max(1, depth-1), stable_len=3, attn_dropout=drop,
                      down_sampling_window=2, down_sampling_layers=2,
                      down_sampling_method='avg', channel_independence=0,
                      decomp_method='moving_avg', moving_avg=5, top_k=3,
                      use_future_temporal_feature=False,
                      stem_ratio=1, downsample_ratio=2, ffn_ratio=1,
                      num_blocks=[1,1,1,1], large_size=[7,7,7,7],
                      small_size=[3,3,3,3], dims=[d]*4, dw_dims=[d]*4,
                      small_kernel_merged=False, use_multi_scale=False,
                      patch_size=4, patch_stride=2)
        if name == 'ModernTCN':
            # Author code only accepts h/t for an unused time-embedding layer.
            # No hourly timestamps are supplied; weekly calendar is in x.
            config['freq'] = 'h'
        self.config = config
        self.net = module.Model(SimpleNamespace(**config))

    def forward(self, x, age=None):
        if self.name in ('PatchTST', 'ModernTCN'):
            y = self.net(x)
        else:
            y = self.net(x,None,None,None)
        if isinstance(y,tuple):
            y = y[0]
        assert y.shape == (len(x),4,self.n_features), (self.name,y.shape)
        return y[:,:,0]
