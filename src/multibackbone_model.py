"""Two pinned Qwen backbones using the existing role/optimizer/paired-window code.

The held Qwen3.5 implementation is not mutated. Native token constants and the
logit vocabulary dimension are bound in private function objects; arithmetic,
control flow, prompts, and RNG addresses remain the original implementation.
"""
import copy
import hashlib
import inspect
import json
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace

from . import verified_train as vt, natural_train as nt, decoder_checkpoint as dc

PROFILES = {
    'qwen25_vl_7b': dict(repository='Qwen/Qwen2.5-VL-7B-Instruct',
        revision='cc594898137f460bfe9f0759e9844b3ce807cfb5',
        model_class='Qwen2_5_VLForConditionalGeneration', module='qwen2_5_vl',
        decoder='Qwen2_5_VLDecoderLayer', layers=28, hidden=3584, q=3584, kv=512,
        vocabulary=152064, patch=14, merge=2,
        config_sha256='77d9ec7321cc572e3579e2c84799c9cadaded63c49ce93b101733349fc330c43'),
    'qwen3_vl_8b': dict(repository='Qwen/Qwen3-VL-8B-Instruct',
        revision='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
        model_class='Qwen3VLForConditionalGeneration', module='qwen3_vl',
        decoder='Qwen3VLTextDecoderLayer', layers=36, hidden=4096, q=4096, kv=1024,
        vocabulary=151936, patch=16, merge=2,
        config_sha256='5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661'),
}
FUNCTION_PINS = {
    'semantic_candidate_scores': '2fe2154194ba734b8d488d2a6540fe6b8943ab2042fcd239a55310b5cc5854bd',
    'conjunction_set_score': '6f3447fe2b4349b2ddb1a4f3be307eeea9216d1370f84148ebe58e7c8ddaf9f7',
    'backward_answers': 'd7d1aedc4f5ba40ef0d54cb603919c9c2580c2e27d8f18b926f2fba872db6653',
    'collect_scale_window': '3922b8dc1df279441b184a1bb7cf5cb23a534b6283832da3e5e6143a7c06825f',
    'sequence_logps': '9c7822e2f8a935331e1827d8166c9f813aea31ace6f2a9b3c7e3ae91a778bd77',
}


def profile(spec):
    vt.require(spec['id'] in PROFILES, 'one of the two released new backbones')
    p = PROFILES[spec['id']]
    vt.require(spec['class'] == p['model_class'] and spec['revision'] == p['revision'],
               'literal official model architecture and revision')
    return dict(p, adapter_layers=[(i+1)*p['layers']//8-1 for i in range(8)])


def bind_literals(function, replacements, expected_counts, overrides=None):
    """Bind only inventoried integer constants; retain bytecode and global APIs."""
    vt.require(hashlib.sha256(inspect.getsource(function).encode()).hexdigest() ==
               FUNCTION_PINS[function.__name__], 'unchanged shared numerical function')
    counts = {key: 0 for key in replacements}
    def replace(value):
        if isinstance(value, CodeType):
            return value.replace(co_consts=tuple(replace(x) for x in value.co_consts))
        if type(value) is tuple:
            return tuple(replace(x) for x in value)
        if type(value) is int and value in replacements:
            counts[value] += 1
            return replacements[value]
        return value
    code = replace(function.__code__)
    vt.require(counts == expected_counts and code.co_code == function.__code__.co_code,
               'exact literal-only adaptation, no instruction changes')
    scope = dict(function.__globals__); scope.update(overrides or {})
    result = FunctionType(code, scope, function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def collector():
    """Actual YES/NO and chat-end IDs shared by the two qualified tokenizers."""
    candidate = bind_literals(nt.semantic_candidate_scores, {13602:14004,8725:8996}, {13602:1,8725:1})
    score = bind_literals(nt.conjunction_set_score, {248046:151645}, {248046:2})
    backward = bind_literals(nt.backward_answers, {248046:151645}, {248046:1})
    return bind_literals(nt.collect_scale_window, {13602:14004,8725:8996}, {13602:1,8725:1},
        dict(semantic_candidate_scores=candidate,conjunction_set_score=score,backward_answers=backward))


def processor(spec, max_pixels=635904):
    import transformers
    import transformers.processing_utils as pu
    p = profile(spec)
    vt.require(vt.sha(Path(spec['path'])/'config.json') == p['config_sha256'], 'literal base model config')
    old = pu.MODALITY_TO_BASE_CLASS_MAPPING.get('tokenizer')
    vt.require(old == ('PreTrainedTokenizerBase','MistralCommonBackend'), 'pinned processor mapping')
    pu.MODALITY_TO_BASE_CLASS_MAPPING['tokenizer'] = ('PreTrainedTokenizerBase',None)
    try:
        value = transformers.AutoProcessor.from_pretrained(spec['path'], local_files_only=True)
    finally:
        pu.MODALITY_TO_BASE_CLASS_MAPPING['tokenizer'] = old
    tok = value.tokenizer
    vt.require(tok.eos_token == '<|im_end|>' and tok.convert_tokens_to_ids('<|im_end|>') == 151645
        and all(tok.encode(text,add_special_tokens=False)==[token]
                and tok.decode([token],skip_special_tokens=False)==text
                and token not in tok.all_special_ids for text,token in [('YES',14004),('NO',8996)]),
        'native single-token policy verbalizers and exact complete-answer boundary')
    ip=value.image_processor
    vt.require(ip.patch_size == p['patch'] and ip.merge_size == p['merge'], 'native visual patch geometry')
    size=dict(ip.size); vt.require(set(size)=={'shortest_edge','longest_edge'}, 'native pixel-area limits')
    vt.require(max_pixels==635904 and size['shortest_edge']<=max_pixels,'fixed shared pixel-area ceiling')
    size['longest_edge']=max_pixels;ip.size=type(ip.size)(**size)
    return value


class DecoderCheckpoint(dc.DecoderCheckpointController):
    """Architecture guards only; uses the existing nonreentrant wrapper/VJP."""
    def __init__(self, runtime):
        import torch
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
        self.runtime,self.torch=runtime,torch
        self._checkpoint,self._early_stop=checkpoint,set_checkpoint_early_stop
        self.model=runtime.p.model; owner=self.model.get_base_model(); p=runtime.profile
        module='transformers.models.'+p['module']+'.modeling_'+p['module']
        vt.require(type(owner).__name__==p['model_class'] and type(owner).__module__==module,
                   'native pinned conditional-generation owner')
        text=owner.model.language_model; layers=text.layers
        vt.require(isinstance(layers,torch.nn.ModuleList) and len(layers)==p['layers']
                   and len({id(x) for x in layers})==p['layers']
                   and not getattr(text,'gradient_checkpointing',False),'complete native decoder layers')
        self.layers=tuple(layers);self._bindings=[];self._wrappers=[];self._signatures=[]
        self._counts=[{k+'_'+e:0 for k in dc._KINDS for e in dc._EVENTS} for _ in layers]
        self._active,self._disabled,self._installed=0,0,False;self._eval()
        for layer in layers:
            cls=type(layer);original=layer.forward; signature=inspect.signature(original)
            vt.require(cls.__name__==p['decoder'] and cls.__module__==module
                and not getattr(layer,'gradient_checkpointing',False)
                and inspect.ismethod(original) and original.__self__ is layer
                and original.__func__ is cls.forward and 'forward' not in layer.__dict__
                and set(signature.parameters)=={'hidden_states','position_embeddings','attention_mask',
                    'position_ids','past_key_values','use_cache','kwargs'},'unmodified native decoder forward')
            self._bindings.append(original);self._signatures.append(signature)
        for index,layer in enumerate(layers):
            wrapper=self._wrapper(index);self._wrappers.append(wrapper);layer.forward=wrapper
        self._installed=True

    def _sequence(self,index,args,kwargs):
        vt.require(self.runtime.phase=='gradient','differentiated sequence phase')
        bound=self._signatures[index].bind(*args,**kwargs);bound.apply_defaults()
        vt.require(bound.arguments['past_key_values'] is None and bound.arguments['use_cache'] is False
            and all(dc._stateless(v,self.torch) for v in bound.arguments.values())
            and self.torch.is_tensor(bound.arguments['hidden_states']), 'cache-free stateless checkpoint inputs')

    def snapshot(self):
        value=super().snapshot();value['layer_count']=len(self.layers)
        value['schema']='multibackbone-decoder-checkpoint-v1';return value


class MultiBackboneModel(vt.Model):
    """Same FP32 loss/AdamW roles with pinned architecture-specific construction."""
    def __init__(self,cfg):
        import torch,transformers,peft
        self.torch,self.cfg=torch,cfg;self.spec=cfg['model'];self.profile=profile(self.spec)
        vt.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'one allocated visible GCD')
        vt.require(torch.__version__=='2.7.1+rocm6.2.4' and transformers.__version__=='5.12.1'
            and peft.__version__=='0.18.1','same pinned native framework')
        vt.require(cfg['solver_lr']==2e-5 and cfg['proposer_lr']==2e-4
            and cfg['answer_target_ending']=='chat_end' and cfg['proposer_policy']=='independent_yes_no_v1',
            'unchanged role rates and positive-set policy contract')
        torch.set_num_threads(7);torch.set_float32_matmul_precision('highest')
        self.seed(cfg['initialization_seed']);self.processor=processor(self.spec,cfg['max_pixels'])
        p=self.profile
        base=getattr(transformers,p['model_class']).from_pretrained(self.spec['path'],local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda:0'}).eval()
        expected={f'model.language_model.layers.{layer}.self_attn.{name}':shape
            for layer in p['adapter_layers'] for name,shape in
            [('q_proj',[p['q'],p['hidden']]),('k_proj',[p['kv'],p['hidden']]),
             ('v_proj',[p['kv'],p['hidden']]),('o_proj',[p['hidden'],p['q']])]}
        actual={name:list(m.weight.shape) for name,m in base.named_modules() if name in expected}
        vt.require(actual==expected,'exact eight-depth q/k/v/o adapter geometry')
        lora=peft.LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias='none',task_type='CAUSAL_LM',target_modules=sorted(actual))
        self.model=peft.get_peft_model(base,lora,adapter_name='solver').eval().float()
        self.model.add_adapter('proposer',copy.deepcopy(lora));self.model.float()
        self.named={r:[(n,v) for n,v in self.model.named_parameters() if 'lora_' in n and '.'+r+'.' in n]
                    for r in ('solver','proposer')}
        vt.require(all(len(v)==64 for v in self.named.values()),'64 distinct trainable tensors per role')
        with torch.no_grad():
            solver=dict(self.named['solver'])
            for name,parameter in self.named['proposer']:parameter.copy_(solver[name.replace('.proposer.','.solver.')])
        vt.require(all(not bool(torch.count_nonzero(v)) for values in self.named.values()
                    for n,v in values if '.lora_B.' in n),'zero-function base adapters')
        vt.require({v.dtype for v in self.model.parameters()}=={torch.float32},'entire model FP32')
        self.optimizers={r:torch.optim.AdamW([v for _,v in values],lr=cfg[r+'_lr'],betas=(.9,.999),eps=1e-8,
            weight_decay=0.,foreach=False,fused=False) for r,values in self.named.items()}
        self.steps=dict(solver=0,proposer=0);self.eos=list(self.model.generation_config.eos_token_id)
        vt.require(self.eos==[151645,151643],'pinned native generation stopping; no Qwen3.5 override')
        self.target_eos_id=151645;self.answer_target_ending='chat_end';self.pad=self.processor.tokenizer.pad_token_id
        self.phase,self.graph_live=None,False;self.p=SimpleNamespace(model=self.model);self.activate('solver')
        self.controller=DecoderCheckpoint(self)
        self.calls=dict(generation=0,sequence=0,backward=0,solver_optimizer=0,proposer_optimizer=0)
        own={id(v) for values in self.named.values() for _,v in values}
        self.base_versions=[(v,v._version) for v in self.model.parameters() if id(v) not in own]
        self.sequence_logps=bind_literals(vt.Model.sequence_logps,{248320:p['vocabulary']},{248320:1}).__get__(self)
        self.compatibility=dict(model=self.spec,profile=p,verbalizer_ids=[14004,8996],target_eos_id=151645,
            generation_eos_ids=self.eos,trainable_tensors_per_role=64,
            trainable_parameters_per_role={r:sum(v.numel() for _,v in values) for r,values in self.named.items()},
            pixel_area_ceiling=cfg['max_pixels'],image_processor_size=dict(self.processor.image_processor.size),
            shared_function_sha256=FUNCTION_PINS)
