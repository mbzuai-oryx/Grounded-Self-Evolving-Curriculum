"""Regression checks for multimodal policy replay and the prospective learnability gate."""

import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.nn import functional as F
import transformers.processing_utils
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, TaskType, get_peft_model

from experiments.methods.ours.learnability.heldout import HeldoutProbe
from src.generative_window import _assign_proposer_credit
from src.verified_train import append_completion

PROJECT = Path(__file__).resolve().parents[4]
DEVICE = torch.device(os.environ.get('ICLR_REPAIR_TEST_DEVICE', 'cpu'))
live = sys.modules['transformers']
if not hasattr(live, 'AutoModelForVision2Seq'):
    live.AutoModelForVision2Seq = live.AutoModelForImageTextToText
spec = importlib.util.spec_from_file_location('evolmm_train_under_test', PROJECT / 'experiments/methods/evolmm/code/src/train.py')
train = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = train
spec.loader.exec_module(train)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        config = Qwen3_5Config(
            text_config=dict(vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                             layer_types=['linear_attention', 'full_attention'], linear_key_head_dim=8,
                             linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32,
                               num_position_embeddings=16, patch_size=2, temporal_patch_size=2, spatial_merge_size=2),
            image_token_id=40, video_token_id=41, vision_start_token_id=42, vision_end_token_id=43,
        )
        self.core = train.VLMCore.__new__(train.VLMCore)
        base = Qwen3_5ForConditionalGeneration(config).to(DEVICE).eval()
        base.generation_config.eos_token_id = [45, 46]
        base.generation_config.pad_token_id = 46
        lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=2, lora_alpha=4, lora_dropout=.05,
                          target_modules=['q_proj', 'v_proj'])
        self.core.model = get_peft_model(base, lora)
        self.core.model.add_adapter('proposer', lora)
        self.core.is_lora = True
        self.core.primary_device = self.core.device = DEVICE
        self.core.tokenizer = SimpleNamespace(eos_token_id=46, encode=lambda *_a, **_k: [15],
                                              decode=lambda *_a, **_k: 'No, there is no cup.')
        self.core.processor = SimpleNamespace(tokenizer=self.core.tokenizer)
        self.core.encode_prompt = self.encode
        self.cfg = train.Config(solver_label='final', group_update=True, kl_coef=.04,
                                kl_adapt_rate=0., fix_kl_ref=True, clear_cache_every=0, lr=1e-3)
        self.images = [torch.zeros(4, 24, device=DEVICE), torch.randn(4, 24, device=DEVICE)]

    def encode(self, pixels, prompt):
        ids = torch.tensor([[42, 40, 43, 11]], device=DEVICE)
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pixels,
                    image_grid_thw=torch.tensor([[1, 2, 2]], device=DEVICE), mm_token_type_ids=(ids == 40).int())

    def updater(self, role='default'):
        self.core.model.set_adapter(role)
        policy = train.VLMRole(self.core, role)
        return train.PolicyUpdater(policy, train.VLMRole(self.core, None), self.cfg, adapter_name=role)

    def test_rollout_keeps_eos_masks_forced_prefix_and_preserves_pixels(self):
        def generate(**inputs):
            suffix = torch.tensor([[12, 45, 46], [12, 13, 14]], device=DEVICE)
            return torch.cat((inputs['input_ids'].expand(2, -1), suffix), dim=1)

        updater = self.updater()
        losses = []
        for pixels in self.images:
            with patch.object(self.core.model, 'generate', side_effect=generate):
                done, cut = self.core.rollouts('default', pixels, 'Q', 2, 3, prefix='Look')
            self.assertEqual(done.token_ids, (12, 45))
            self.assertEqual(cut.token_ids, (12, 13, 14))
            self.assertTrue(done.finished)
            self.assertFalse(cut.finished)
            self.assertEqual(done.inputs['input_ids'][0, -1].item(), 15)
            batch = append_completion(done.inputs, done.token_ids, torch)
            with torch.no_grad():
                logits = self.core.model(**batch, use_cache=False).logits
                expected = F.cross_entropy(logits[0, -3:-1], batch['input_ids'][0, -2:]).item()
            stats = updater.step(pixels, 'Q', done, 1., group_pos=(0, 2))
            self.assertAlmostEqual(stats['ce_loss'], expected, places=5)
            losses.append(stats['ce_loss'])
        self.assertGreater(abs(losses[0] - losses[1]), 1e-5)
        self.assertEqual(train.final_answer_check('No, there is no cup.', 'yesno', 'no')[0], 1.)
        self.assertEqual(train.score_final_rollout(cut, 'yesno', 'no')[0], 0.)
        self.assertEqual(train.final_answer_check('remer', 'text', 'remer', phrase_max_words=12)[0], 1.)
        long_text = 'Looking at the chart carefully we compare all bars and conclude the second highest bar is remer'
        self.assertEqual(train.final_answer_check(long_text, 'text', 'remer', phrase_max_words=0)[0], 0.)
        long_marked = 'Looking at the chart carefully we compare all bars and find Answer: remer'
        self.assertEqual(train.final_answer_check(long_marked, 'text', 'remer', phrase_max_words=0)[0], 1.)
        self.assertEqual(train.final_answer_check(long_marked, 'text', 'remer', phrase_max_words=12)[0], 0.)
        self.assertEqual(train.extract_final_value('The sum is 42.\nFinal Answer: 42', 'number'), '42')
        self.assertEqual(train.extract_final_value('Let us verify.\nAnswer: B', 'letter'), 'B')
        self.assertEqual(train.final_answer_check('66.8%', 'chart_num_text', '66.8')[0], 0.)
        self.assertEqual(train.final_answer_check('To find the answer, 80 - 13.2 = 66.8.\nAnswer: 66.8', 'chart_num_text', '66.8')[0], 1.)
        self.assertEqual(train.extract_final_value('66.8%', 'chart_num_text'), '')
        self.assertEqual(train.extract_final_value('Answer: 66.8', 'chart_num_text'), '66.8')

    def test_dr_grpo_loss_norm_gives_unbiased_per_token_pg_and_token_mean_kl(self):
        self.cfg.loss_norm = 'dr_grpo'
        updater = self.updater()
        with torch.no_grad():
            for name, param in self.core.model.named_parameters():
                if '.lora_B.default.' in name:
                    param.normal_(std=.2)
        pixels = self.images[1]
        short_r = train.Rollout('B', (12, 45), True, self.encode(pixels, 'Q'), 4)
        long_r = train.Rollout('a b c d e', (12, 13, 14, 15, 16, 45), True, self.encode(pixels, 'Q'), 4)
        s_short = updater.step(pixels, 'Q', short_r, 1., baseline=0.5, accum_only=True)
        s_long = updater.step(pixels, 'Q', long_r, 1., baseline=0.5, accum_only=True)
        self.assertAlmostEqual(
            s_short['loss_total'],
            0.5 * s_short['ce_loss'] * (len(short_r.token_ids) / 64.0) + self.cfg.kl_coef * s_short['kl_loss'],
            places=5,
        )
        self.assertAlmostEqual(
            s_long['loss_total'],
            0.5 * s_long['ce_loss'] * (len(long_r.token_ids) / 64.0) + self.cfg.kl_coef * s_long['kl_loss'],
            places=5,
        )

    def test_generation_and_replay_log_probabilities_agree(self):
        captured = []
        original = self.core.model.generate

        def generate(**inputs):
            result = original(**inputs, return_dict_in_generate=True, output_logits=True, forced_eos_token_id=45)
            captured.extend(result.logits)
            return result.sequences

        with patch.object(self.core.model, 'generate', side_effect=generate):
            rollout, = self.core.rollouts('default', self.images[1], 'Q', 1, 5, prefix='Look')
        self.assertTrue(rollout.finished)
        reference = torch.stack(captured[:len(rollout.token_ids)], dim=1)
        batch = append_completion(rollout.inputs, rollout.token_ids, torch)
        with torch.no_grad():
            replay = self.core.model(**batch, use_cache=False).logits[:, -len(rollout.token_ids) - 1:-1]
        tokens = batch['input_ids'][:, -len(rollout.token_ids):].unsqueeze(-1)
        torch.testing.assert_close(replay.log_softmax(-1).gather(-1, tokens),
                                   reference.log_softmax(-1).gather(-1, tokens), atol=2e-5, rtol=2e-5)

    def test_zero_advantage_still_updates_kl_and_other_adapter_stays_fixed(self):
        updater = self.updater('proposer')
        model = self.core.model
        with torch.no_grad():
            for name, param in model.named_parameters():
                if '.lora_B.proposer.' in name:
                    param.normal_(std=.3)
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        model.set_adapter('default')
        pixels = self.images[1]
        rollout = train.Rollout('no', (12, 45), True, self.encode(pixels, 'Q'), 4)
        stats = updater.step(pixels, 'Q', rollout, 1., baseline=1.)
        self.assertGreater(stats['kl_loss'], 0.)
        self.assertGreater(stats['grad_norm'], 0.)
        changed = [name for name, param in model.named_parameters() if not torch.equal(before[name], param)]
        self.assertTrue(changed and all('.proposer.' in name for name in changed))
        self.assertEqual(model.active_adapter, 'default')

    def test_fixed_bank_loop_keeps_kl_on_equal_rewards(self):
        trainer = train.SQLM_VLM_Trainer.__new__(train.SQLM_VLM_Trainer)
        trainer.cfg = self.cfg
        self.cfg.solver_prompt = 'bank'
        self.cfg.skip_zero_var = True
        self.cfg.num_solver_samples = 2
        self.cfg.total_steps = 1
        self.cfg.save_every = 0
        trainer.solver_updater = self.updater()
        trainer.solver = trainer.solver_updater.policy
        trainer.solver_baseline = 0.
        trainer.momentum = .9
        trainer.wandb_run = None
        pixels = self.images[1]
        item = dict(qid='test', kind='photo_exists', question='Q', answer_type='yesno', answers=['no'])
        trainer.bank = SimpleNamespace(sample_by_iter=lambda _: (pixels, item))
        with torch.no_grad():
            for name, param in self.core.model.named_parameters():
                if '.lora_B.default.' in name:
                    param.normal_(std=.3)
        rollout = train.Rollout('No, there is no cup.', (12, 45), True, self.encode(pixels, 'Q'), 4)
        with TemporaryDirectory() as directory, patch.object(self.core, 'rollouts', side_effect=lambda _a, _i, _p, n, *_: [rollout] * n):
            trainer.run_dir = directory
            trainer.train()
            row = json.loads((Path(directory) / 'iter_log.jsonl').read_text())
        self.assertEqual(row['correct'], [1., 1.])
        self.assertTrue(row['zero_var'])
        self.assertFalse(row['zero_var_skip'])
        self.assertGreater(row['solver_kl_mean'], 0.)
        self.assertGreater(row['solver_grad_norms'][-1], 0.)


class GateAndCreditTests(unittest.TestCase):
    def test_historical_checkpoints_cannot_resume_into_repaired_updater(self):
        with TemporaryDirectory() as directory:
            cfg = train.Config(output_dir=directory, wandb_run_name='run', keep_all_checkpoints=True)
            root = Path(directory) / 'run'
            for step in (4, 8):
                checkpoint = root / f'step_{step:05d}'
                (checkpoint / 'solver').mkdir(parents=True)
                (checkpoint / 'SAVE_OK').touch()
                (checkpoint / 'solver/checkpoint_meta.json').write_text(json.dumps({'is_lora': True}))
            with self.assertRaisesRegex(SystemExit, 'different training replay'):
                train.maybe_autoresume(cfg)
            latest = root / 'step_00008'
            (latest / 'solver/checkpoint_meta.json').write_text(json.dumps({'is_lora': True, 'replay_schema': train.REPLAY_SCHEMA}))
            self.assertEqual(train.maybe_autoresume(cfg).start_step, 8)
            self.assertTrue((root / 'step_00004/SAVE_OK').exists())

    def test_duplicate_credit_is_marginal_for_each_matching_candidate(self):
        lines = [dict(group=0, image=0, key=key, reward=1., text=key) for key in ('x', 'x', 'y')]
        _assign_proposer_credit(lines, False)
        self.assertEqual([line['reward'] for line in lines], [1., .75, 1.])
        self.assertEqual([line['advantage'] for line in lines], [-.25, -.25, 0.])

    def test_impossible_step_zero_gate_and_paired_endpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (4, 4), 'red').save(root / 'train.png')
            Image.new('RGB', (4, 4), 'blue').save(root / 'probe.png')
            items = [dict(qid='p', kind='chart', image_path=str(root / 'probe.png'),
                          question='Q', answer_type='number', answers=['1'])]
            (root / 'bank.json').write_text(json.dumps(items))
            spec_file = root / 'spec.json'
            spec_file.write_text(json.dumps(dict(bank='bank.json', kind='chart', min_gain=.1, max_cut_increase=0)))
            training = [dict(qid='t', image_path=str(root / 'train.png'))]
            score = lambda rollout, *_: (rollout.credit, False)

            def solver(base_correct):
                def rollouts(adapter, *_a, **_kw):
                    return [SimpleNamespace(credit=float(base_correct or adapter is not None), finished=True)]
                return SimpleNamespace(core=SimpleNamespace(rollouts=rollouts), adapter_name='default')

            feasible, impossible = root / 'feasible', root / 'impossible'
            feasible.mkdir()
            impossible.mkdir()
            probe = HeldoutProbe(spec_file, training, impossible, 5, 10, score)
            with self.assertRaisesRegex(SystemExit, 'headroom 0.000'):
                probe.preflight(solver(True), 0)
            probe = HeldoutProbe(spec_file, training, feasible, 5, 10, score)
            probe.preflight(solver(False), 0)
            checkpoint = feasible / 'step_00005'
            checkpoint.mkdir()
            (checkpoint / 'SAVE_OK').touch()
            probe.finish(solver(False))
            result = json.loads((feasible / 'learnability_step_00005.json').read_text())
            self.assertTrue(result['passed'])
            self.assertEqual(result['gain'], 1.)
            Image.new('RGB', (4, 4), 'red').save(root / 'probe.png')
            with self.assertRaisesRegex(ValueError, 'duplicates training pixels'):
                HeldoutProbe(spec_file, training, feasible, 5, 10, score)

    def test_block_diagonal_lora_direct_sum_exact(self):
        from experiments.methods.ours.hard_questions.consolidate_v4 import block_diagonal_lora_tensors
        g = torch.Generator().manual_seed(7)
        t1 = {
            'm_shared.lora_A.weight': torch.randn(16, 64, generator=g),
            'm_shared.lora_B.weight': torch.randn(48, 16, generator=g),
        }
        t2 = {
            'm_shared.lora_A.weight': torch.randn(32, 64, generator=g),
            'm_shared.lora_B.weight': torch.randn(48, 32, generator=g),
            'm_excl.lora_A.weight': torch.randn(32, 40, generator=g),
            'm_excl.lora_B.weight': torch.randn(32, 32, generator=g),
        }
        comb = block_diagonal_lora_tensors(t1, t2, 16, 32, w_pd=0.50, w_v4=0.55, w_excl=0.85)
        self.assertEqual(tuple(comb['m_shared.lora_A.weight'].shape), (48, 64))
        self.assertEqual(tuple(comb['m_excl.lora_A.weight'].shape), (48, 40))
        dw_shared = 2.0 * (comb['m_shared.lora_B.weight'] @ comb['m_shared.lora_A.weight'])
        ref_shared = 0.50 * 2.0 * (t1['m_shared.lora_B.weight'] @ t1['m_shared.lora_A.weight']) + \
                     0.55 * 2.0 * (t2['m_shared.lora_B.weight'] @ t2['m_shared.lora_A.weight'])
        torch.testing.assert_close(dw_shared, ref_shared, atol=1e-5, rtol=1e-5)
        dw_excl = 2.0 * (comb['m_excl.lora_B.weight'] @ comb['m_excl.lora_A.weight'])
        ref_excl = 0.85 * 2.0 * (t2['m_excl.lora_B.weight'] @ t2['m_excl.lora_A.weight'])
        torch.testing.assert_close(dw_excl, ref_excl, atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
