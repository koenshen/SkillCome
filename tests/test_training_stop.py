import math
import unittest

from skillopt.evaluation.training_stop import TrainingStopConfig, TrainingStopState, observe_step


class TrainingStopTests(unittest.TestCase):
    def test_rhos_only_change_earliest_step(self):
        for rho, earliest in [(0.5, 20), (0.75, 30)]:
            with self.subTest(rho=rho):
                cfg = TrainingStopConfig.from_cfg({"train_early_stop_rho": str(rho)})
                self.assertEqual(cfg.delta, 0.5)
                state = TrainingStopState()
                flags = [observe_step(state, cfg, step=i, total_steps=40, candidate_scores=None,
                                      reference_scores={"a": 0})["stop"] for i in range(1, 41)]
                self.assertEqual(flags.index(True) + 1, earliest)
                self.assertFalse(flags[-1])

    def test_partial_pairing_and_resume(self):
        cfg = TrainingStopConfig()
        ref = {"a": 1, "b": 0, "c": 0, "unasked": 1}
        state = TrainingStopState()
        first = observe_step(state, cfg, step=1, total_steps=40,
                             candidate_scores={"b": 1, "c": 1}, reference_scores=ref)
        self.assertEqual((first["n"], first["d"], first["u"], first["partial"]), (2, 2, 2, True))
        self.assertAlmostEqual(first["z"], math.sqrt(2))
        self.assertEqual(state.flat_steps, 0)
        clone = TrainingStopState.from_dict(state.to_dict())
        for i in range(2, 6):
            kwargs = dict(step=i, total_steps=40, candidate_scores=None, reference_scores=ref)
            self.assertEqual(observe_step(state, cfg, **kwargs), observe_step(clone, cfg, **kwargs))
        self.assertEqual(state.flat_steps, 3)

    def test_invalid_data_cannot_advance_counter(self):
        cfg, state = TrainingStopConfig(), TrainingStopState()
        for scores, step in [({"missing": 0}, 1), ({}, 1), ({"a": 1.5}, 1), (None, 2)]:
            with self.assertRaises(ValueError):
                observe_step(state, cfg, step=step, total_steps=40, candidate_scores=scores,
                             reference_scores={"a": 0})
        self.assertEqual(state.n_obs, 0)

    def test_regular_finish_and_recent_gain(self):
        cfg = TrainingStopConfig(rho=0.5)
        st = TrainingStopState()
        for i in range(1, 11):
            result = observe_step(st, cfg, step=i, total_steps=10, candidate_scores=None,
                                  reference_scores={"a": 0})
            self.assertFalse(result["stop"])
        st = TrainingStopState(n_obs=19, flat_steps=19)
        r = observe_step(st, cfg, step=20, total_steps=40, candidate_scores={"a": 1}, reference_scores={"a": 0})
        self.assertFalse(r["stop"])
        self.assertEqual(st.flat_steps, 0)
