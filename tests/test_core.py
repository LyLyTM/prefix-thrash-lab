import random
import unittest

from prefix_thrash_lab.core import (Cache, Params, all_hit_service,
                                    all_miss_capacity, all_miss_service,
                                    context_len, oracle_cap, simulate)


class TestArithmetic(unittest.TestCase):
    def test_context_growth(self):
        p = Params()
        self.assertEqual(context_len(p, 0), 16)
        self.assertEqual(context_len(p, 15), 76)

    def test_all_miss_service(self):
        p = Params()
        self.assertEqual(all_miss_service(p), 736.0)

    def test_all_hit_service_below_all_miss(self):
        p = Params()
        self.assertLess(all_hit_service(p), all_miss_service(p))
        # only the first context + per-round deltas ever miss
        p0 = Params(c_hit=0.0)
        self.assertEqual(all_hit_service(p0), 16 + 15 * 4)

    def test_capacity_scales_with_replicas(self):
        self.assertAlmostEqual(all_miss_capacity(Params(replicas=4)),
                               4 * all_miss_capacity(Params()))


class TestCache(unittest.TestCase):
    def test_insert_and_resident_prefix(self):
        c = Cache(100, "lru", random.Random(0))
        c.touch_insert(1, 40)
        self.assertEqual(c.resident_prefix(1), 40)
        self.assertEqual(c.resident_prefix(2), 0)

    def test_lru_evicts_oldest(self):
        c = Cache(100, "lru", random.Random(0))
        c.touch_insert(1, 60)
        c.touch_insert(2, 60)  # over capacity -> session 1 evicted
        self.assertEqual(c.resident_prefix(1), 0)
        self.assertEqual(c.resident_prefix(2), 60)

    def test_touch_refreshes_lru(self):
        c = Cache(100, "lru", random.Random(0))
        c.touch_insert(1, 40)
        c.touch_insert(2, 40)
        c.touch_insert(1, 44)  # refresh session 1
        c.touch_insert(3, 40)  # evicts session 2, the oldest stamp
        self.assertEqual(c.resident_prefix(1), 44)
        self.assertEqual(c.resident_prefix(2), 0)
        self.assertEqual(c.resident_prefix(3), 40)

    def test_oversized_context_evicts_itself(self):
        c = Cache(10, "lru", random.Random(0))
        c.touch_insert(1, 50)  # bigger than the whole cache: cannot stay
        self.assertEqual(c.resident_prefix(1), 0)
        c0 = Cache(0, "lru", random.Random(0))
        c0.touch_insert(1, 40)
        self.assertEqual(c0.resident_prefix(1), 0)

    def test_fifo_ignores_touch(self):
        c = Cache(100, "fifo", random.Random(0))
        c.touch_insert(1, 40)
        c.touch_insert(2, 40)
        c.touch_insert(1, 44)  # touch does not refresh FIFO age
        c.touch_insert(3, 40)  # evicts session 1, oldest insertion
        self.assertEqual(c.resident_prefix(1), 0)
        self.assertEqual(c.resident_prefix(2), 40)

    def test_drop_frees_space(self):
        c = Cache(100, "lru", random.Random(0))
        c.touch_insert(1, 60)
        c.drop(1)
        self.assertEqual(c.used, 0)


class TestSimulation(unittest.TestCase):
    def test_infinite_cache_max_hit_rate(self):
        p = Params(cache_blocks=10 ** 9)
        r = simulate(p, 2.0 * all_miss_capacity(p), seed=1)
        # theoretical max: every prefix block hits, only new blocks miss
        self.assertAlmostEqual(r.hit_rate, 660 / 736, delta=0.01)
        self.assertLess(r.median_latency, 20)

    def test_zero_cache_no_hits(self):
        p = Params(cache_blocks=0)
        r = simulate(p, 0.5 * all_miss_capacity(p), seed=1)
        self.assertEqual(r.hit_rate, 0.0)

    def test_shared_prefix_floor(self):
        p = Params(cache_blocks=0, shared_prefix=16)
        r = simulate(p, 0.5 * all_miss_capacity(p), seed=1)
        self.assertGreater(r.hit_rate, 0.2)

    def test_deterministic_same_seed(self):
        p = Params()
        a = simulate(p, 3.0 * all_miss_capacity(p), seed=7)
        b = simulate(p, 3.0 * all_miss_capacity(p), seed=7)
        self.assertEqual(a.hit_blocks, b.hit_blocks)
        self.assertEqual(a.completed, b.completed)

    def test_thrashing_collapse(self):
        p = Params()
        ok = simulate(p, 2.0 * all_miss_capacity(p), seed=1)
        bad = simulate(p, 6.0 * all_miss_capacity(p), seed=1)
        self.assertGreater(ok.hit_rate, 0.85)
        self.assertLess(bad.hit_rate, 0.05)
        self.assertGreater(bad.queue_slope(0.5 * p.horizon, p.horizon), 0)
        self.assertGreater(bad.median_latency, 100 * ok.median_latency)

    def test_cap_rescues_throughput(self):
        lam = 6.0 * all_miss_capacity(Params())
        none = simulate(Params(), lam, seed=1)
        capped = simulate(Params(policy="cap", cap=16), lam, seed=1)
        self.assertGreater(capped.hit_rate, 0.85)
        self.assertGreater(capped.completed, 5 * none.completed)

    def test_cap_bounds_active(self):
        p = Params(policy="cap", cap=8)
        r = simulate(p, 6.0 * all_miss_capacity(p), seed=1)
        self.assertLessEqual(max(q for _, q in r.active_samples), 8)

    def test_shed_rejects(self):
        p = Params(policy="shed", cap=8)
        r = simulate(p, 6.0 * all_miss_capacity(p), seed=1)
        self.assertGreater(r.rejected, 0)
        self.assertGreater(r.hit_rate, 0.85)

    def test_oracle_cap_finds_sane_value(self):
        p = Params(horizon=30000.0)
        best, scores = oracle_cap(p, 6.0 * all_miss_capacity(p),
                                  caps=[4, 16, 64], seeds=(0, 1))
        self.assertEqual(best, 16)
        self.assertLess(scores[16], scores[64])


if __name__ == "__main__":
    unittest.main()
