# Promoted into the single active codebase on 2026-09-19.
# Historical source: experiments/vcsd_prior_baseline_v1/checkpoint_core.py
# SHA256: b869197c32bf1daa54b9ea90e2c9916284bc646a7f200a7e5cd7ffe757ae2d9d
# This dependency-free helper retains the established checkpoint arithmetic.
"""Controlled decoder-only activation recomputation; no model construction or IO.

``install(runtime)`` wraps the 32 pinned Qwen3_5 decoder *instance* forwards.
No parameters, buffers, training flags, configurations or top-level forwards are
changed. Only grad-enabled calls in runtime.phase == 'gradient' are checkpointed,
and these must explicitly use_cache=False with past_key_values=None. No-grad
teacher/generation calls use the captured ordinary forward unchanged.

Nonreentrant checkpointing preserves RNG, accepts native keyword arguments and
does not require frozen input embeddings to require gradients. Early stopping
is disabled when each checkpoint is created, so every recomputed layer finishes
and started/completed counters describe complete physical layer calls. This
adds recomputation work, not a different loss or update rule.

Caller obligations: source-pin this helper and the native modeling module; keep
all model modules in eval mode; keep parameters and tensor inputs unchanged from
forward through VJP; set runtime.phase='gradient' during that VJP; do not compile
or retain graphs; dispose/release the managed graph before disable/restore.
The contexts capture a bound layer forward and its native tensor arguments, not
top-model mutable caches or rope_deltas. Actual logits/gradient parity and native
memory feasibility still require qualification; CPU fixtures prove neither.
No sequence/token/precision/loss/optimizer setting is modified here.
"""

from contextlib import contextmanager
from functools import wraps
import inspect


_MODULE = 'transformers.models.qwen3_5.modeling_qwen3_5'
_KINDS = ('original', 'recompute', 'bypass_no_grad', 'bypass_disabled')
_EVENTS = ('started', 'completed', 'failed')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _stateless(value, torch):
    if value is None or type(value) in (bool, int, float, str) or torch.is_tensor(value):
        return True
    if type(value) is tuple:
        return all(_stateless(item, torch) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _stateless(item, torch) for key, item in value.items())
    return False


class DecoderCheckpointController:
    """Use install(); snapshot() is cumulative and contains no model tensors."""

    def __init__(self, runtime):
        import torch
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        self.runtime, self.torch = runtime, torch
        self._checkpoint, self._early_stop = checkpoint, set_checkpoint_early_stop
        self.model = runtime.p.model
        _require(not getattr(runtime, '_vcsd_student_graph_live', False), 'install before a managed student graph')
        # policy.model is the native PEFT wrapper. Resolve its Qwen owner using
        # the same explicit API as the qualified native feature helpers.
        owner = self.model.get_base_model()
        _require(type(owner).__name__ == 'Qwen3_5ForConditionalGeneration' and
                 type(owner).__module__ == _MODULE, 'native Qwen conditional-generation owner')
        text = owner.model.language_model
        layers = text.layers
        _require(isinstance(layers, torch.nn.ModuleList) and len(layers) == 32 and
                 len({id(layer) for layer in layers}) == 32, 'exact 32 distinct native decoder layers')
        _require(text.config.num_hidden_layers == 32 and len(text.config.layer_types) == 32,
                 'native 32-layer configuration')
        _require(getattr(text, 'gradient_checkpointing', False) is False,
                 'native training-mode checkpointing must remain disabled')
        self.layers = tuple(layers)
        self._bindings, self._wrappers, self._signatures = [], [], []
        self._counts = [{f'{kind}_{event}': 0 for kind in _KINDS for event in _EVENTS}
                        for _ in self.layers]
        self._active, self._disabled, self._installed = 0, 0, False
        self._eval()
        # Validate all bindings before writing any instance forward attribute.
        for index, layer in enumerate(self.layers):
            cls = type(layer)
            original = layer.forward
            _require(cls.__name__ == 'Qwen3_5DecoderLayer' and cls.__module__ == _MODULE,
                     'exact pinned native decoder class')
            _require(layer.layer_type in ('linear_attention', 'full_attention') and
                     layer.layer_type == text.config.layer_types[index], 'native layer-type order')
            _require(getattr(layer, 'gradient_checkpointing', False) is False,
                     'no nested native checkpointing')
            _require(inspect.ismethod(original) and original.__self__ is layer and
                     original.__func__ is cls.forward, 'unmodified native bound layer forward')
            _require('forward' not in layer.__dict__, 'no existing instance forward override')
            signature = inspect.signature(original)
            _require(tuple(signature.parameters) == ('hidden_states', 'position_embeddings',
                     'attention_mask', 'position_ids', 'past_key_values', 'kwargs'),
                     'pinned native decoder forward signature')
            self._bindings.append(original)
            self._signatures.append(signature)
        for index, layer in enumerate(self.layers):
            wrapper = self._wrapper(index)
            self._wrappers.append(wrapper)
            layer.forward = wrapper
        self._installed = True

    def _eval(self):
        _require(all(module.training is False for module in self.model.modules()),
                 'model and all submodules stay in eval mode')

    def _installed_guard(self):
        _require(self._installed, 'checkpoint controller remains installed')
        _require(all(layer.forward is wrapper for layer, wrapper in zip(self.layers, self._wrappers)),
                 'checkpoint forward bindings unchanged')

    def _sequence(self, index, args, kwargs):
        _require(getattr(self.runtime, 'phase', None) == 'gradient', 'differentiated sequence/VJP phase is gradient')
        bound = self._signatures[index].bind(*args, **kwargs)
        bound.apply_defaults()
        _require(bound.arguments['past_key_values'] is None and
                 bound.arguments['kwargs'].get('use_cache') is False,
                 'differentiated decoder requires explicit use_cache=False and no past')
        _require(all(_stateless(value, self.torch) for value in bound.arguments.values()),
                 'only tensor/scalar stateless decoder inputs')
        _require(self.torch.is_tensor(bound.arguments['hidden_states']), 'native hidden-state tensor')

    @contextmanager
    def _counted(self, index, kind):
        self._installed_guard()
        self._eval()
        if kind in ('original', 'recompute'):
            _require(self.torch.is_grad_enabled() and getattr(self.runtime, 'phase', None) == 'gradient',
                     'original and recompute execution require gradient phase')
        self._counts[index][f'{kind}_started'] += 1
        self._active += 1
        try:
            yield
        except BaseException:
            self._counts[index][f'{kind}_failed'] += 1
            raise
        else:
            self._counts[index][f'{kind}_completed'] += 1
        finally:
            self._active -= 1

    def _wrapper(self, index):
        original = self._bindings[index]

        @wraps(original)
        def forward(*args, **kwargs):
            self._installed_guard()
            self._eval()
            if not self.torch.is_grad_enabled():
                with self._counted(index, 'bypass_no_grad'):
                    return original(*args, **kwargs)
            self._sequence(index, args, kwargs)
            if self._disabled:
                with self._counted(index, 'bypass_disabled'):
                    return original(*args, **kwargs)
            # PyTorch captures accelerator RNG devices from positional tensors.
            # Native calls already pass hidden_states positionally; also support
            # an equivalent keyword-only invocation without losing RNG capture.
            if not args:
                kwargs = dict(kwargs)
                args = (kwargs.pop('hidden_states'),)
            context_fn = lambda: (self._counted(index, 'original'), self._counted(index, 'recompute'))
            with self._early_stop(False):
                return self._checkpoint(original, *args, use_reentrant=False, preserve_rng_state=True,
                                        context_fn=context_fn, determinism_check='default', **kwargs)
        return forward

    @contextmanager
    def disabled(self):
        """Ordinary native path for a short-prefix parity call and its VJP."""
        self._installed_guard()
        _require(self._active == 0 and not getattr(self.runtime, '_vcsd_student_graph_live', False),
                 'disable only between released graphs and layer calls')
        self._disabled += 1
        try:
            yield self
        finally:
            self._disabled -= 1

    def snapshot(self):
        keys = tuple(self._counts[0])
        return {'schema': 'vcsd-decoder-checkpoint-v1', 'layer_count': 32,
                'use_reentrant': False, 'preserve_rng_state': True, 'early_stop': False,
                'installed': self._installed, 'disabled_depth': self._disabled,
                'active_contexts': self._active,
                'totals': {key: sum(row[key] for row in self._counts) for key in keys},
                'layers': [dict(layer_index=index, **row) for index, row in enumerate(self._counts)]}

    def restore(self):
        """Restore descriptor binding exactly; never restore while a graph lives."""
        self._installed_guard()
        _require(self._active == 0 and self._disabled == 0 and
                 not getattr(self.runtime, '_vcsd_student_graph_live', False),
                 'restore only after all layer calls and managed graphs are released')
        for layer in self.layers:
            del layer.forward
        self._installed = False


def install(runtime):
    """Install one controlled wrapper; duplicate installation fails preflight."""
    return DecoderCheckpointController(runtime)
