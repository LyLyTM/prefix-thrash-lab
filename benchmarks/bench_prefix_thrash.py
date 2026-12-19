"""Benchmark tables for prefix_thrash_lab. Run: PYTHONPATH=. python3 benchmarks/bench_prefix_thrash.py"""
import time

from prefix_thrash_lab.core import (Params, all_hit_service, all_miss_capacity,
                                    all_miss_service, context_len, simulate)

SEEDS = range(4)
BASE = Params()


def avg(p, ratio, seeds=SEEDS, **kw):
    lam = ratio * all_miss_capacity(p)
    rs = [simulate(p, lam, seed=s, **kw) for s in seeds]
    n = len(rs)
    return {
        "hit": sum(r.hit_rate for r in rs) / n,
        "med": sum(r.median_latency for r in rs) / n,
        "p99": sum(r.p99_latency for r in rs) / n,
        "sess": sum(r.median_session_time for r in rs) / n,
        "done": sum(r.completed for r in rs) / n,
        "rej": sum(r.rejected for r in rs) / n,
        "q": sum(r.mean_queue(0.75 * p.horizon, p.horizon) for r in rs) / n,
        "slope": sum(r.queue_slope(0.5 * p.horizon, p.horizon) for r in rs) / n,
    }


def max_hit_rate(p):
    total = sum(context_len(p, r) for r in range(p.rounds))
    new = p.l0 + (p.rounds - 1) * p.delta
    return (total - new) / total


def cliff_ratio(p, lo=0.25, hi=12.0):
    """Largest load ratio keeping hit rate above 90% of its theoretical max."""
    thresh = 0.9 * max_hit_rate(p)
    for _ in range(7):
        mid = (lo + hi) / 2
        if avg(p, mid, seeds=range(6))["hit"] > thresh:
            lo = mid
        else:
            hi = mid
    return lo


def footprint_ratio(p):
    """Predicted cliff: resident footprint = concurrency x avg context = C.
    Concurrency at ratio r is ~ r * lam_allmiss * R * think (Little)."""
    avg_ctx = sum(context_len(p, r) for r in range(p.rounds)) / p.rounds
    conc_per_ratio = all_miss_capacity(p) * p.rounds * p.think
    return p.cache_blocks / (avg_ctx * conc_per_ratio)


t0 = time.time()
print(f"all-miss service/session {all_miss_service(BASE):.0f}, "
      f"all-hit {all_hit_service(BASE):.1f} "
      f"(hit capacity = {all_miss_service(BASE)/all_hit_service(BASE):.2f}x all-miss)")

print("\n== 1. Load sweep (C=1024, think=200) ==")
print("ratio  hit    med_lat  p99_lat  queue  slope     done")
for ratio in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.25, 3.5, 4.0, 5.0, 6.0, 8.0]:
    m = avg(BASE, ratio)
    print(f"{ratio:5.2f}  {m['hit']:.3f}  {m['med']:7.0f}  {m['p99']:7.0f}  "
          f"{m['q']:5.0f}  {m['slope']:+.5f}  {m['done']:.0f}")

print("\n== 2. Cliff ratio vs cache size (hit>0.8) ==")
print("C      cliff  footprint_pred  C/avg_ctx")
for C in [256, 512, 1024, 2048, 4096]:
    p = Params(cache_blocks=C)
    print(f"{C:5d}  {cliff_ratio(p):5.2f}  {footprint_ratio(p):14.2f}  {C/46:9.1f}")

print("\n== 3. Cliff ratio vs think time (C=1024) ==")
print("think  cliff  footprint_pred")
for th in [50, 100, 200, 400, 800]:
    p = Params(think=float(th))
    print(f"{th:5d}  {cliff_ratio(p):5.2f}  {footprint_ratio(p):14.2f}")

print("\n== 4. Hit cost c_hit: cliff + hit-capacity ratio ==")
print("c_hit  cliff  hit_capacity_x")
for ch in [0.0, 0.02, 0.1, 0.25, 0.5]:
    p = Params(c_hit=ch)
    print(f"{ch:5.2f}  {cliff_ratio(p):5.2f}  "
          f"{all_miss_service(p)/all_hit_service(p):14.2f}")

print("\n== 5. Concurrency cap sweep at ratio 6 (oracle = argmin med session) ==")
print("cap    hit    med_sess  done  queue")
for cap in [4, 8, 12, 16, 20, 24, 28, 32, 48]:
    m = avg(Params(policy="cap", cap=cap), 6.0)
    print(f"{cap:4d}  {m['hit']:.3f}  {m['sess']:8.0f}  {m['done']:4.0f}  {m['q']:5.0f}")
m = avg(BASE, 6.0)
print(f"none  {m['hit']:.3f}  {m['sess']:8.0f}  {m['done']:4.0f}  {m['q']:5.0f}")

print("\n== 6. Oracle cap vs cache size at ratio 6 ==")
print("C      oracle_cap  C/avg_ctx  med_sess_oracle")
for C in [256, 512, 1024, 2048]:
    caps = [2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64]
    scores = {c: avg(Params(cache_blocks=C, policy="cap", cap=c), 6.0,
                     seeds=range(4))["sess"] for c in caps}
    best = min(scores, key=scores.get)
    print(f"{C:5d}  {best:10d}  {C/46:9.1f}  {scores[best]:15.0f}")

print("\n== 7. Admission policies at ratio 6 ==")
print("policy        hit    med_sess  done  rejected")
for name, p in [("none", Params()),
                ("cap16", Params(policy="cap", cap=16)),
                ("cap24", Params(policy="cap", cap=24)),
                ("shed16", Params(policy="shed", cap=16)),
                ("shed24", Params(policy="shed", cap=24)),
                ("pause q>4", Params(policy="pause", pause_queue=4, pause_time=200.0)),
                ("pause q>16", Params(policy="pause", pause_queue=16, pause_time=200.0))]:
    m = avg(p, 6.0)
    print(f"{name:12s}  {m['hit']:.3f}  {m['sess']:8.0f}  {m['done']:4.0f}  {m['rej']:8.0f}")

print("\n== 8. Admission tax at low load (ratio 1.5, cap not needed) ==")
print("cap    hit    med_sess  done")
for cap in [4, 8, 12, 16, 24]:
    m = avg(Params(policy="cap", cap=cap), 1.5)
    print(f"{cap:4d}  {m['hit']:.3f}  {m['sess']:8.0f}  {m['done']:4.0f}")
m = avg(BASE, 1.5)
print(f"none  {m['hit']:.3f}  {m['sess']:8.0f}  {m['done']:4.0f}")

print("\n== 9. Burst surge on base ratio 1.5 (n sessions in 1000 time units) ==")
print("burst  policy  hit    med_sess  done  queue_end")
for n in [60, 120, 240]:
    for name, p in [("none", Params()), ("cap16", Params(policy="cap", cap=16))]:
        m = avg(p, 1.5, burst=(n, 1000.0))
        print(f"{n:5d}  {name:6s}  {m['hit']:.3f}  {m['sess']:8.0f}  {m['done']:4.0f}  {m['q']:9.0f}")

print("\n== 10. Recovery: ratio 6 until t=8000, then drop; hit measured t>40000 ==")
print("ratio_after  policy  hit_late  queue_end  done")
for r_after in [0.5, 1.0, 2.0, 3.0]:
    for name, kw in [("none", {}), ("cap16", {"policy": "cap", "cap": 16})]:
        p = Params(warmup_frac=40000.0 / 60000.0, **kw)
        lam2 = r_after * all_miss_capacity(p)
        rs = [simulate(p, 6.0 * all_miss_capacity(p), seed=s,
                       lam_after=(8000.0, lam2)) for s in SEEDS]
        q = sum(r.mean_queue(0.9 * p.horizon, p.horizon) for r in rs) / 4
        done = sum(r.completed for r in rs) / 4
        hit = sum(r.hit_rate for r in rs) / 4
        print(f"{r_after:11.1f}  {name:6s}  {hit:8.3f}  {q:9.0f}  {done:4.0f}")

print("\n== 11. Eviction policy near cliff (ratio 3.5) and beyond (4.5) ==")
print("eviction  hit@3.5  med@3.5  hit@4.5  med@4.5")
for ev in ["lru", "fifo", "random"]:
    p = Params(eviction=ev)
    a, b = avg(p, 3.5), avg(p, 4.5)
    print(f"{ev:8s}  {a['hit']:.3f}    {a['med']:7.0f}  {b['hit']:.3f}    {b['med']:7.0f}")

print("\n== 12. Session shape: rounds R / growth delta (cliff ratio) ==")
print("R   delta  cliff  footprint_pred  all_miss_svc")
for R, d in [(4, 4), (8, 4), (16, 4), (32, 4), (16, 1), (16, 16)]:
    p = Params(rounds=R, delta=d)
    print(f"{R:2d}  {d:5d}  {cliff_ratio(p):5.2f}  {footprint_ratio(p):14.2f}  "
          f"{all_miss_service(p):12.0f}")

print("\n== 13. Fixed decode cost per round (dilution) ==")
print("decode  hit@2  med@2  hit@4  med@4  cliff")
for dec in [0, 20, 50, 100]:
    p = Params(decode=float(dec))
    a, b = avg(p, 2.0), avg(p, 4.0)
    print(f"{dec:6d}  {a['hit']:.3f}  {a['med']:5.0f}  {b['hit']:.3f}  {b['med']:5.0f}  "
          f"{cliff_ratio(p):5.2f}")

print("\n== 14. Scheduling: FCFS vs short-first (fewest rounds done) ==")
print("priority     hit@4  med@4  sess@4  hit@6  done@6")
for pr in ["fcfs", "short_first"]:
    p = Params(priority=pr)
    a, b = avg(p, 4.0), avg(p, 6.0)
    print(f"{pr:12s}  {a['hit']:.3f}  {a['med']:5.0f}  {a['sess']:6.0f}  "
          f"{b['hit']:.3f}  {b['done']:6.0f}")

print("\n== 15. Four replicas: pinned vs least-loaded, full vs split cache ==")
print("routing/cache      hit@3  med@3  hit@5  med@5  done@5  hit@7  done@7")
for routing, C in [("pinned", 1024), ("least_loaded", 1024),
                   ("pinned", 256), ("least_loaded", 256)]:
    p = Params(replicas=4, cache_blocks=C, routing=routing)
    a, b, c = avg(p, 3.0), avg(p, 5.0), avg(p, 7.0)
    print(f"{routing:12s} C={C:4d}  {a['hit']:.3f}  {a['med']:5.0f}  {b['hit']:.3f}  "
          f"{b['med']:5.0f}  {b['done']:6.0f}  {c['hit']:.3f}  {c['done']:6.0f}")

print("\n== 16. Shared system-prompt prefix at ratio 6 (no admission) ==")
print("shared  hit    med_lat  done")
for sh in [0, 4, 8, 12, 16]:
    m = avg(Params(shared_prefix=sh), 6.0)
    print(f"{sh:6d}  {m['hit']:.3f}  {m['med']:7.0f}  {m['done']:4.0f}")

print(f"\nelapsed {time.time()-t0:.1f}s")
