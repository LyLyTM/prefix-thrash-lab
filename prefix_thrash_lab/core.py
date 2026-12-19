"""Toy discrete-event simulation of prefix-cache thrashing in LLM agent serving.

Model (after arXiv:2612.29390, "Prefix-Cache Thrashing: Stability Limits and
Admission Control in LLM Agent Serving"):

- Agent sessions arrive as a Poisson process (or a burst). Each session runs
  R rounds; round r re-sends a context of L_r = L0 + r*delta blocks, so the
  prefix grows. Between rounds the agent "thinks" (tool call) for an
  exponential time.
- One server, FCFS queue. Serving a round costs
  miss_blocks * c_miss + hit_blocks * c_hit (+ optional fixed decode cost),
  where hit_blocks is the resident prefix length in a block-level LRU
  prefix cache of capacity C blocks. Lookup happens when service starts,
  so time spent waiting in queue can get a session's prefix evicted by
  other sessions' insertions -- the self-reinforcing collapse mechanism.
- Admission policies: none, concurrency cap (excess sessions wait outside,
  unadmitted), shedding (reject arrivals above cap), pause (delay the next
  round while the server queue is long).

All numbers are toy-model numbers, not the paper's.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Params:
    rounds: int = 16          # rounds per session
    l0: int = 16              # context blocks in round 0
    delta: int = 4            # new blocks appended per round
    think: float = 200.0      # mean think time between rounds
    c_miss: float = 1.0       # prefill cost per missed block
    c_hit: float = 0.02       # prefill cost per hit block
    decode: float = 0.0       # fixed per-round decode cost
    cache_blocks: int = 1024  # prefix cache capacity in blocks
    eviction: str = "lru"     # lru | fifo | random
    policy: str = "none"      # none | cap | shed | pause
    cap: int = 24             # concurrency cap for cap/shed
    pause_queue: int = 8      # pause next round while queue longer than this
    pause_time: float = 100.0
    horizon: float = 60000.0  # simulated time horizon
    warmup_frac: float = 0.25 # ignore metrics before this fraction
    replicas: int = 1
    routing: str = "pinned"   # pinned | least_loaded (multi-replica)
    priority: str = "fcfs"    # fcfs | short_first (fewest rounds done first)
    shared_prefix: int = 0    # blocks of system prompt shared by all sessions


def context_len(p: Params, r: int) -> int:
    return p.l0 + r * p.delta


def all_miss_service(p: Params) -> float:
    """Total server time one session costs if every round fully misses."""
    return sum(context_len(p, r) * p.c_miss + p.decode for r in range(p.rounds))


def all_hit_service(p: Params) -> float:
    """Server time if the whole prefix always hits (only new blocks miss)."""
    total = 0.0
    for r in range(p.rounds):
        new = p.l0 if r == 0 else p.delta
        total += new * p.c_miss + (context_len(p, r) - new) * p.c_hit + p.decode
    return total


def all_miss_capacity(p: Params) -> float:
    """Session arrival rate the server sustains with zero hits."""
    return p.replicas / all_miss_service(p)


class Cache:
    """Block-level prefix cache. Each session's resident prefix is a set of
    segments (start_block, length, stamp); stamp is last touch (LRU) or
    insertion time (FIFO). Eviction removes oldest-stamped segments first;
    a partially evicted prefix hits only up to its first missing block."""

    def __init__(self, capacity: int, eviction: str, rng: random.Random):
        self.capacity = capacity
        self.eviction = eviction
        self.rng = rng
        self.segments: dict[int, list[list]] = {}  # sid -> [start, len, stamp]
        self.used = 0
        self.clock = 0

    def resident_prefix(self, sid: int) -> int:
        segs = sorted(self.segments.get(sid, []))
        hit = 0
        for start, length, _ in segs:
            if start > hit:
                break
            hit = max(hit, start + length)
        return hit

    def touch_insert(self, sid: int, length: int) -> None:
        """After serving a round, the full context of `length` blocks is
        resident and freshly stamped; evict oldest segments over capacity."""
        self.clock += 1
        old = self.segments.get(sid, [])
        self.used -= sum(s[1] for s in old)
        stamp = self.clock
        if self.eviction == "fifo" and old:
            stamp = min(s[2] for s in old)  # FIFO keeps original insertion age
        self.segments[sid] = [[0, length, stamp]]
        self.used += length
        while self.used > self.capacity:
            victim_sid, victim_idx = None, None
            best = None
            for s, segs in self.segments.items():
                for i, seg in enumerate(segs):
                    key = self.rng.random() if self.eviction == "random" else seg[2]
                    if best is None or key < best:
                        best, victim_sid, victim_idx = key, s, i
            if victim_sid is None:
                break
            seg = self.segments[victim_sid].pop(victim_idx)
            self.used -= seg[1]
            if not self.segments[victim_sid]:
                del self.segments[victim_sid]

    def drop(self, sid: int) -> None:
        old = self.segments.pop(sid, [])
        self.used -= sum(s[1] for s in old)


@dataclass
class Session:
    sid: int
    arrival: float
    round: int = 0
    replica: int = 0
    ready_at: float = 0.0
    done: bool = False


@dataclass
class Result:
    arrived: int = 0
    admitted: int = 0
    rejected: int = 0
    completed: int = 0
    hit_blocks: int = 0
    ctx_blocks: int = 0
    latencies: list = field(default_factory=list)      # round ready->done
    session_times: list = field(default_factory=list)  # arrival->done
    queue_samples: list = field(default_factory=list)  # (t, total queued)
    active_samples: list = field(default_factory=list)
    busy_time: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.hit_blocks / self.ctx_blocks if self.ctx_blocks else 0.0

    def pct(self, xs: list, q: float) -> float:
        if not xs:
            return float("nan")
        ys = sorted(xs)
        return ys[min(len(ys) - 1, int(q * len(ys)))]

    @property
    def median_latency(self) -> float:
        return self.pct(self.latencies, 0.5)

    @property
    def p99_latency(self) -> float:
        return self.pct(self.latencies, 0.99)

    @property
    def median_session_time(self) -> float:
        return self.pct(self.session_times, 0.5)

    def queue_slope(self, t0: float, t1: float) -> float:
        """Least-squares slope of queued requests over [t0, t1]."""
        pts = [(t, q) for t, q in self.queue_samples if t0 <= t <= t1]
        if len(pts) < 2:
            return 0.0
        n = len(pts)
        mt = sum(t for t, _ in pts) / n
        mq = sum(q for _, q in pts) / n
        den = sum((t - mt) ** 2 for t, _ in pts)
        return sum((t - mt) * (q - mq) for t, q in pts) / den if den else 0.0

    def mean_queue(self, t0: float, t1: float) -> float:
        pts = [q for t, q in self.queue_samples if t0 <= t <= t1]
        return sum(pts) / len(pts) if pts else 0.0


def simulate(p: Params, lam: float, seed: int = 0,
             burst: tuple[int, float] | None = None,
             lam_after: tuple[float, float] | None = None) -> Result:
    """Run the DES. `lam` = session arrival rate. `burst=(n, window)` adds n
    extra sessions uniformly in [0, window]. `lam_after=(t, lam2)` switches
    the arrival rate at time t (recovery experiments)."""
    rng = random.Random(seed)
    res = Result()
    caches = [Cache(p.cache_blocks, p.eviction, rng) for _ in range(p.replicas)]
    queues: list[list] = [[] for _ in range(p.replicas)]  # heap or list
    busy_until = [0.0] * p.replicas
    sessions: dict[int, Session] = {}
    active = 0                      # admitted, unfinished sessions
    waiting_admission: deque[int] = deque()
    events: list = []               # (time, seq, kind, sid)
    seq = 0

    def push(t, kind, sid):
        nonlocal seq
        seq += 1
        heapq.heappush(events, (t, seq, kind, sid))

    # arrival process
    next_arrival = rng.expovariate(lam) if lam > 0 else math.inf
    next_sid = 0
    if burst:
        n, window = burst
        for _ in range(n):
            push(rng.uniform(0, window), "arrive", -1)

    sample_every = p.horizon / 400.0
    next_sample = 0.0
    warmup_t = p.warmup_frac * p.horizon
    cur_lam = lam

    def queue_len() -> int:
        return sum(len(q) for q in queues)

    def admit(sess: Session, t: float) -> None:
        nonlocal active
        active += 1
        res.admitted += 1
        if p.routing == "least_loaded" and p.replicas > 1:
            sess.replica = min(range(p.replicas),
                               key=lambda i: len(queues[i]) + (busy_until[i] > t))
        else:
            sess.replica = sess.sid % p.replicas
        sess.ready_at = t
        enqueue_round(sess, t)

    def enqueue_round(sess: Session, t: float) -> None:
        if p.priority == "short_first":
            heapq.heappush(queues[sess.replica],
                           (sess.round, sess.ready_at, sess.sid))
        else:
            queues[sess.replica].append(sess.sid)
        try_start(sess.replica, t)

    def try_start(rep: int, t: float) -> None:
        if busy_until[rep] > t or not queues[rep]:
            return
        if p.priority == "short_first":
            _, _, sid = heapq.heappop(queues[rep])
        else:
            sid = queues[rep].pop(0)
        sess = sessions[sid]
        length = context_len(p, sess.round)
        hit = min(caches[rep].resident_prefix(sid), length)
        if p.shared_prefix:
            hit = max(hit, min(p.shared_prefix, length))
        miss = length - hit
        service = miss * p.c_miss + hit * p.c_hit + p.decode
        busy_until[rep] = t + service
        res.busy_time += service
        if t >= warmup_t:
            res.hit_blocks += hit
            res.ctx_blocks += length
        push(t + service, "served", sid)

    t = 0.0
    while True:
        next_event_t = events[0][0] if events else math.inf
        t = min(next_event_t, next_arrival)
        if t > p.horizon or t == math.inf:
            break
        if lam_after and t >= lam_after[0] and cur_lam != lam_after[1]:
            cur_lam = lam_after[1]
            if cur_lam > 0 and next_arrival == math.inf:
                next_arrival = t + rng.expovariate(cur_lam)
        while next_sample <= t:
            res.queue_samples.append((next_sample, queue_len()))
            res.active_samples.append((next_sample, active))
            next_sample += sample_every
        if next_arrival <= next_event_t:
            t = next_arrival
            push(t, "arrive", -1)
            next_arrival = t + rng.expovariate(cur_lam) if cur_lam > 0 else math.inf
            continue
        t, _, kind, sid = heapq.heappop(events)
        if kind == "arrive":
            sess = Session(sid=next_sid, arrival=t)
            sessions[next_sid] = sess
            next_sid += 1
            res.arrived += 1
            if p.policy == "shed" and active >= p.cap:
                res.rejected += 1
                sess.done = True
            elif p.policy == "cap" and active >= p.cap:
                waiting_admission.append(sess.sid)
            else:
                admit(sess, t)
        elif kind == "ready":  # think time over, next round wants service
            sess = sessions[sid]
            if p.policy == "pause" and queue_len() > p.pause_queue:
                push(t + p.pause_time, "ready", sid)
            else:
                sess.ready_at = t
                enqueue_round(sess, t)
        elif kind == "served":
            sess = sessions[sid]
            rep = sess.replica
            length = context_len(p, sess.round)
            caches[rep].touch_insert(sid, length)
            if t >= warmup_t:
                res.latencies.append(t - sess.ready_at)
            sess.round += 1
            if sess.round >= p.rounds:
                sess.done = True
                active -= 1
                if t >= warmup_t:
                    res.completed += 1
                    res.session_times.append(t - sess.arrival)
                caches[rep].drop(sid)
                while waiting_admission and active < p.cap:
                    admit(sessions[waiting_admission.popleft()], t)
            else:
                push(t + rng.expovariate(1.0 / p.think), "ready", sid)
            try_start(rep, t)
    return res


def oracle_cap(p: Params, lam: float, caps: list[int], seeds=(0, 1, 2),
               metric: str = "median_session_time") -> tuple[int, dict]:
    """Brute-force the best concurrency cap for one scenario."""
    scores = {}
    for cap in caps:
        q = Params(**{**p.__dict__, "policy": "cap", "cap": cap})
        vals = [getattr(simulate(q, lam, seed=s), metric) for s in seeds]
        scores[cap] = sum(vals) / len(vals)
    best = min(scores, key=scores.get)
    return best, scores
