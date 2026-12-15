import dataclasses
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from tiny_voca.config import Config
from tiny_voca.export import export
from tiny_voca.model import TinyVoca
from tiny_voca.train import TrainingSystem


def tier2_config(speakers=("F1", "GF2", "M1", "NM", "SW"), **extra):
    return dataclasses.replace(
        Config(),
        speakers=speakers,
        channels=192,
        heads=4,
        feedforward=512,
        encoder_layers=4,
        frame_channels=144,
        frame_feedforward=432,
        frame_heads=4,
        prosody_blocks=("attn", "convnext"),
        acoustic_blocks=("convnext:1", "convnext:2", "convnext:4", "convnext:2", "convnext:1"),
        duration_separable=True,
        norm_type="rmsnorm",
        rope_layout="half",
        **extra,
    )


class Tier2Tests(unittest.TestCase):
    def test_legacy_config_dict_and_fingerprint_unchanged(self):
        c = Config()
        d = c.to_dict()
        for key in ("frame_channels", "frame_feedforward", "frame_heads", "prosody_blocks",
                    "acoustic_blocks", "duration_separable", "norm_type", "rope_layout"):
            self.assertNotIn(key, d)
        self.assertEqual(Config.from_dict(d), c)

    def test_tier2_config_roundtrip_and_param_budget(self):
        c = tier2_config()
        back = Config.from_dict(c.to_dict())
        self.assertEqual(back, c)
        self.assertEqual(back.fingerprint, c.fingerprint)
        m = TinyVoca(c)
        n = sum(p.numel() for p in m.parameters())
        # ~2.47M params for 5 voices (vs ~4.54M baseline)
        self.assertGreater(n, 2_300_000)
        self.assertLess(n, 2_600_000)

    def test_tier2_batched_equals_alone(self):
        torch.manual_seed(0)
        c = tier2_config()
        m = TinyVoca(c).eval()
        tokens = torch.tensor([[1, 5, 8, 12, 2, 0, 0], [1, 7, 9, 11, 14, 15, 2]])
        stress = torch.zeros_like(tokens)
        lengths = torch.tensor([5, 7])
        speakers = torch.tensor([0, 2])
        with torch.no_grad():
            h_both, mask_both = m.encode(tokens, stress, lengths, speakers)
            h_alone, mask_alone = m.encode(tokens[:1, :5], stress[:1, :5], lengths[:1], speakers[:1])
            self.assertTrue(torch.allclose(h_both[0, :5], h_alone[0], atol=1e-5))
            durs = torch.tensor([[2, 4, 3, 5, 2, 0, 0], [2, 3, 4, 3, 4, 5, 2]])
            f_both, fm_both, _ = m.expand(h_both, durs, mask_both, speakers)
            f_alone, fm_alone, _ = m.expand(h_alone, durs[:1, :5], mask_alone, speakers[:1])
            self.assertTrue(torch.allclose(f_both[0, :16], f_alone[0], atol=1e-5))
            ph_both, p_both = m.predict_prosody(f_both, fm_both)
            ph_alone, p_alone = m.predict_prosody(f_alone, fm_alone)
            self.assertTrue(torch.allclose(p_both[0, :16], p_alone[0], atol=1e-5))
            ac_both = m.decode(ph_both, m.hard_prosody(p_both), fm_both)
            ac_alone = m.decode(ph_alone, m.hard_prosody(p_alone), fm_alone)
            self.assertTrue(torch.allclose(ac_both[0, :16], ac_alone[0], atol=1e-5))

    def test_tier2_training_and_distillation_step(self):
        torch.manual_seed(1)
        speakers = ("F1", "M1")
        teacher_cfg = dataclasses.replace(Config(), speakers=speakers)
        student_cfg = tier2_config(
            speakers=speakers,
            aperiodicity=((0.0, 0.0), (1000.0, 0.5)),
            aperiodicity_bands=(250.0, 750.0, 1500.0, 3000.0, 6000.0, 10000.0),
            glottal_noise=True,
        )
        teacher = TinyVoca(teacher_cfg).eval()
        system = TrainingSystem(student_cfg)
        B, N, T = 2, 8, 32
        tokens = torch.randint(5, student_cfg.vocab_size, (B, N))
        durations = torch.full((B, N), 4, dtype=torch.long)
        batch = {
            "tokens": tokens,
            "stress": torch.zeros_like(tokens),
            "token_lengths": torch.full((B,), N, dtype=torch.long),
            "speakers": torch.tensor([0, 1]),
            "durations": durations,
            "frame_lengths": torch.full((B,), T, dtype=torch.long),
            "prosody": torch.randn(B, T, 3),
            "pitch_trusted": torch.ones(B, T),
            "mel": torch.randn(B, T, student_cfg.n_mels),
            "wave": torch.randn(B, T * student_cfg.hop),
        }
        batch["prosody"][..., 1] = 1.0
        loss, terms, _ = system.objective(batch, teacher_probability=0.5, teacher_model=teacher, distill_weight=1.0)
        self.assertIn("distill", terms)
        loss.backward()
        self.assertGreater(system.model.bridge.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(system.model.vocoder.aperiodic.weight.grad.abs().sum().item(), 0.0)

    def test_distillation_maps_teacher_voices_by_name(self):
        """The batch carries the student's speaker indices; a teacher listing the voices in another order must
        still be asked for the same voice (fr5v lists F1, M1, GF2 ... while a new config may list F1, GF2, M1)."""
        torch.manual_seed(3)
        teacher_a = TinyVoca(dataclasses.replace(Config(), speakers=("F1", "M1", "GF2"))).eval()
        teacher_b = TinyVoca(dataclasses.replace(Config(), speakers=("GF2", "F1", "M1"))).eval()
        state = teacher_a.state_dict()
        perm = torch.tensor([2, 0, 1])   # teacher_b row i = teacher_a row perm[i]
        for key in ("voices.weight", "frame_voices.weight"):
            state[key] = state[key][perm]
        teacher_b.load_state_dict(state)
        for p in teacher_b.vocoder.parameters():
            torch.nn.init.normal_(p, std=0.05)
        teacher_a.vocoder.load_state_dict(teacher_b.vocoder.state_dict())
        system = TrainingSystem(tier2_config(speakers=("F1", "GF2", "M1"))).eval()
        B, N, T = 3, 8, 32
        tokens = torch.randint(5, system.model.config.vocab_size, (B, N))
        batch = {"tokens": tokens, "stress": torch.zeros_like(tokens), "token_lengths": torch.full((B,), N),
                 "speakers": torch.tensor([0, 1, 2]), "durations": torch.full((B, N), 4, dtype=torch.long),
                 "frame_lengths": torch.full((B,), T), "prosody": torch.randn(B, T, 3), "pitch_trusted": torch.ones(B, T),
                 "mel": torch.randn(B, T, system.model.config.n_mels), "wave": torch.randn(B, T * system.model.config.hop)}
        results = []
        for teacher in (teacher_a, teacher_b):
            torch.manual_seed(4)
            _, terms, _ = system.objective(batch, teacher_probability=1.0, teacher_model=teacher, distill_weight=1.0,
                                           random_phase=False)
            results.append(float(terms["distill"]))
        self.assertAlmostEqual(results[0], results[1], places=5)

    def test_prosody_only_distillation_leaves_the_vocoder_heads_alone(self):
        """--distill-mode prosody: the distillation term reaches the prosody head, never the vocoder heads."""
        torch.manual_seed(5)
        speakers = ("F1", "M1")
        teacher = TinyVoca(dataclasses.replace(Config(), speakers=("M1", "F1"))).eval()
        for p in teacher.parameters():
            torch.nn.init.normal_(p, std=0.05) if p.ndim >= 2 else None
        system = TrainingSystem(tier2_config(speakers=speakers))
        for p in system.model.vocoder.parameters():
            torch.nn.init.normal_(p, std=0.05)
        B, N, T = 2, 8, 32
        tokens = torch.randint(5, system.model.config.vocab_size, (B, N))
        batch = {"tokens": tokens, "stress": torch.zeros_like(tokens), "token_lengths": torch.full((B,), N),
                 "speakers": torch.tensor([0, 1]), "durations": torch.full((B, N), 4, dtype=torch.long),
                 "frame_lengths": torch.full((B,), T), "prosody": torch.randn(B, T, 3), "pitch_trusted": torch.ones(B, T),
                 "mel": torch.randn(B, T, system.model.config.n_mels), "wave": torch.randn(B, T * system.model.config.hop)}
        grads = {}
        for mode in ("all", "prosody"):
            system.zero_grad(set_to_none=True)
            torch.manual_seed(6)
            _, terms, _ = system.objective(batch, teacher_probability=0.0, teacher_model=teacher, distill_weight=1.0,
                                           distill_mode=mode, random_phase=False)
            terms["distill"].backward()
            head = system.model.vocoder.harmonic.weight.grad
            grads[mode] = (0.0 if head is None else float(head.abs().sum()), float(system.model.prosody_head.weight.grad.abs().sum()),
                           float(terms["distill"]))
        self.assertGreater(grads["all"][0], 0.0)
        self.assertEqual(grads["prosody"][0], 0.0)
        self.assertGreater(grads["prosody"][1], 0.0)
        self.assertLess(grads["prosody"][2], grads["all"][2])

    def test_tier2_onnx_export_matches_pytorch(self):
        torch.manual_seed(2)
        c = tier2_config()
        m = TinyVoca(c).eval()
        for p in m.vocoder.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=0.02)
        tokens = torch.randint(5, c.vocab_size, (1, 20))
        stress = torch.zeros_like(tokens)
        lengths = torch.tensor([20])
        speakers = torch.tensor([1])
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = Path(tmp) / "tier2_opt.onnx"
            export(m, onnx_path, external_noise=True, optimized=True)
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            noise = torch.randn(1, c.hop * c.max_frames)
            # Match exact noise passed to PyTorch synthesize
            with torch.inference_mode():
                hidden, mask = m.encode(tokens, stress, lengths, speakers)
                durs = m.predict_durations(hidden, mask, tokens, 1.0)
                frames, fmask, flen = m.expand(hidden, durs, mask, speakers)
                phid, pros = m.predict_prosody(frames, fmask)
                ends = durs.cumsum(1)
                frame = torch.arange(frames.shape[1])[None]
                owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
                vowel = m.vowel_tokens[tokens].gather(1, owner) & fmask
                pros = torch.cat((pros[..., :1], torch.where(vowel, pros[..., 1].clamp_min(2.0), pros[..., 1])[..., None], pros[..., 2:]), dim=-1)
                ac = m.decode(phid, m.hard_prosody(pros), fmask)
                T = int(flen[0])
                wave_pt = m.vocoder(ac, m.frequency(pros[..., 0]), flen, noise=noise[:, :T * c.hop], speakers=speakers)
            wave_ort, durs_ort = sess.run(None, {
                "tokens": tokens.numpy(),
                "stress": stress.numpy(),
                "voice": speakers.numpy(),
                "speed": np.array([1.0], dtype=np.float32),
                "pitch_shift": np.array([0.0], dtype=np.float32),
                "pitch_range": np.array([1.0], dtype=np.float32),
                "noise": noise.numpy(),
            })
            self.assertTrue(np.array_equal(durs.numpy(), durs_ort))
            max_diff = float(np.abs(wave_pt.numpy() - wave_ort).max())
            self.assertLess(max_diff, 1e-3, f"ONNX vs PyTorch diff too large: {max_diff}")

    def test_sp_pause_threshold_uses_sp_token(self):
        from tiny_voca.text import SYMBOL_TO_ID
        c = tier2_config()
        m = TinyVoca(c).eval()
        tokens = torch.tensor([[SYMBOL_TO_ID["<bos>"], 6, SYMBOL_TO_ID["<sp>"], 7, SYMBOL_TO_ID["<eos>"]]])
        stress = torch.zeros_like(tokens)
        lengths = torch.tensor([tokens.shape[1]])
        speakers = torch.tensor([0])
        with torch.no_grad():
            hidden, mask = m.encode(tokens, stress, lengths, speakers)
            d_hi = m.predict_durations(hidden, mask, tokens, speed=1.0, sp_pause_threshold=0.9999)
            d_lo = m.predict_durations(hidden, mask, tokens, speed=1.0, sp_pause_threshold=0.0001)
        self.assertEqual(int(d_hi[0, 2]), 0)
        self.assertGreaterEqual(int(d_lo[0, 2]), 1)


if __name__ == "__main__":
    unittest.main()
