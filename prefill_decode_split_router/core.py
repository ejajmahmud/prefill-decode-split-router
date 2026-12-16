"""Core disaggregated prefill/decode pool routing and SLA simulator."""
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple


VALID_PRIORITIES = {"voice": 0, "interactive": 1, "batch": 2}
VALID_POLICIES = {"sla_aware", "least_queue", "round_robin"}


class RouterConfigError(ValueError):
    """Raised when worker pools, policies, or request parameters are invalid."""


@dataclass
class PrefillWorker:
    """Represents a compute-optimized prefill worker node."""

    worker_id: str
    prefill_tok_per_sec: float = 16000.0
    kv_transfer_gbps: float = 200.0
    available_at_ms: float = 0.0
    assigned_requests: int = 0
    processed_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise RouterConfigError("PrefillWorker worker_id must be non-empty")
        if self.prefill_tok_per_sec <= 0:
            raise RouterConfigError("prefill_tok_per_sec must be positive")
        if self.kv_transfer_gbps <= 0:
            raise RouterConfigError("kv_transfer_gbps must be positive")


@dataclass
class DecodeWorker:
    """Represents a memory-bandwidth-optimized decode worker node."""

    worker_id: str
    decode_tok_per_sec: float = 180.0
    kv_capacity_mb: float = 8192.0
    max_concurrent_slots: int = 32
    kv_used_mb: float = 0.0
    slot_free_times_ms: List[float] = field(default_factory=list)
    assigned_requests: int = 0
    generated_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise RouterConfigError("DecodeWorker worker_id must be non-empty")
        if self.decode_tok_per_sec <= 0:
            raise RouterConfigError("decode_tok_per_sec must be positive")
        if self.kv_capacity_mb <= 0:
            raise RouterConfigError("kv_capacity_mb must be positive")
        if self.max_concurrent_slots <= 0:
            raise RouterConfigError("max_concurrent_slots must be positive")


@dataclass(frozen=True)
class InferenceRequest:
    """Incoming LLM inference request with SLA targets."""

    request_id: str
    prompt_tokens: int
    expected_output_tokens: int
    priority: str = "interactive"
    arrival_ms: float = 0.0
    ttft_sla_ms: float = 250.0
    tpot_sla_ms: float = 30.0
    kv_bytes_per_token: int = 131072  # 128 KB/token (e.g., 8B-70B GQA fp16)

    def __post_init__(self) -> None:
        if not self.request_id:
            raise RouterConfigError("request_id must be non-empty")
        if self.prompt_tokens <= 0:
            raise RouterConfigError("prompt_tokens must be positive")
        if self.expected_output_tokens <= 0:
            raise RouterConfigError("expected_output_tokens must be positive")
        if self.priority not in VALID_PRIORITIES:
            raise RouterConfigError(f"Unsupported priority: {self.priority}")
        if self.arrival_ms < 0:
            raise RouterConfigError("arrival_ms cannot be negative")
        if self.ttft_sla_ms <= 0 or self.tpot_sla_ms <= 0:
            raise RouterConfigError("SLA targets must be positive")
        if self.kv_bytes_per_token <= 0:
            raise RouterConfigError("kv_bytes_per_token must be positive")


@dataclass(frozen=True)
class RequestTrace:
    """Per-request routing trace and latency breakdown."""

    request_id: str
    priority: str
    prefill_worker: str
    decode_worker: str
    kv_cache_mb: float
    prefill_queue_ms: float
    prefill_compute_ms: float
    kv_transfer_ms: float
    decode_queue_ms: float
    ttft_ms: float
    tpot_ms: float
    total_latency_ms: float
    ttft_sla_met: bool
    tpot_sla_met: bool
    sla_met: bool


@dataclass(frozen=True)
class SimulationReport:
    """Aggregated routing simulation output."""

    policy: str
    traces: List[RequestTrace]
    summary: Dict[str, float]
    worker_stats: Dict[str, Dict[str, float]]

    def to_dict(self) -> Dict[str, object]:
        return {
            "policy": self.policy,
            "summary": self.summary,
            "worker_stats": self.worker_stats,
            "traces": [asdict(t) for t in self.traces],
        }


def compute_kv_cache_mb(total_tokens: int, kv_bytes_per_token: int) -> float:
    """Calculate KV cache footprint in megabytes (base-2 MiB)."""
    if total_tokens <= 0 or kv_bytes_per_token <= 0:
        raise RouterConfigError("Token count and kv_bytes_per_token must be positive")
    return (total_tokens * kv_bytes_per_token) / (1024.0 * 1024.0)


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    if pct < 0 or pct > 100:
        raise RouterConfigError("pct must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return float(ordered[low] * (1.0 - frac) + ordered[high] * frac)


def _clone_pools(
    prefill_pool: Sequence[PrefillWorker],
    decode_pool: Sequence[DecodeWorker],
) -> Tuple[List[PrefillWorker], List[DecodeWorker]]:
    p_clones = [
        PrefillWorker(
            worker_id=w.worker_id,
            prefill_tok_per_sec=w.prefill_tok_per_sec,
            kv_transfer_gbps=w.kv_transfer_gbps,
            available_at_ms=w.available_at_ms,
        )
        for w in prefill_pool
    ]
    d_clones = [
        DecodeWorker(
            worker_id=w.worker_id,
            decode_tok_per_sec=w.decode_tok_per_sec,
            kv_capacity_mb=w.kv_capacity_mb,
            max_concurrent_slots=w.max_concurrent_slots,
        )
        for w in decode_pool
    ]
    return p_clones, d_clones


def _pick_prefill_worker(
    workers: List[PrefillWorker],
    req: InferenceRequest,
    policy: str,
    rr_idx: int,
) -> PrefillWorker:
    if policy == "round_robin":
        return workers[rr_idx % len(workers)]
    if policy == "least_queue":
        return min(workers, key=lambda w: (w.available_at_ms, w.assigned_requests))

    # sla_aware: protect voice/interactive TTFT by minimizing finish time,
    # and slightly prefer faster workers for large prompts.
    def score(w: PrefillWorker) -> Tuple[float, float]:
        wait = max(0.0, w.available_at_ms - req.arrival_ms)
        compute = (req.prompt_tokens / w.prefill_tok_per_sec) * 1000.0
        headroom_penalty = max(0.0, (wait + compute) - req.ttft_sla_ms * 0.75) * 4.0
        return (wait + compute + headroom_penalty, -w.prefill_tok_per_sec)

    return min(workers, key=score)


def _release_finished_slots(worker: DecodeWorker, at_ms: float) -> None:
    if not worker.slot_free_times_ms:
        return
    worker.slot_free_times_ms = [t for t in worker.slot_free_times_ms if t > at_ms]


def _pick_decode_worker(
    workers: List[DecodeWorker],
    req: InferenceRequest,
    kv_mb: float,
    kv_ready_ms: float,
    policy: str,
    rr_idx: int,
) -> DecodeWorker:
    feasible = [w for w in workers if kv_mb <= w.kv_capacity_mb]
    if not feasible:
        raise RouterConfigError(
            f"Request {req.request_id} requires {kv_mb:.2f} MB KV cache, exceeding all decode workers"
        )

    for w in feasible:
        _release_finished_slots(w, kv_ready_ms)

    if policy == "round_robin":
        return feasible[rr_idx % len(feasible)]

    def earliest_slot_ms(w: DecodeWorker) -> float:
        active = len(w.slot_free_times_ms)
        if active < w.max_concurrent_slots:
            return kv_ready_ms
        ordered = sorted(w.slot_free_times_ms)
        return ordered[0]

    if policy == "least_queue":
        return min(feasible, key=lambda w: (earliest_slot_ms(w), len(w.slot_free_times_ms)))

    # sla_aware: account for decode concurrency contention slowing TPOT
    def score(w: DecodeWorker) -> Tuple[float, float]:
        slot_start = earliest_slot_ms(w)
        decode_wait = max(0.0, slot_start - kv_ready_ms)
        active_after = min(w.max_concurrent_slots, len(w.slot_free_times_ms) + 1)
        contention_factor = 1.0 + 0.08 * max(0, active_after - 1)
        est_tpot = (1000.0 / w.decode_tok_per_sec) * contention_factor
        tpot_penalty = max(0.0, est_tpot - req.tpot_sla_ms) * 15.0
        return (decode_wait + tpot_penalty + est_tpot, len(w.slot_free_times_ms))

    return min(feasible, key=score)


def simulate_disaggregated_routing(
    requests: Sequence[InferenceRequest],
    prefill_pool: Sequence[PrefillWorker],
    decode_pool: Sequence[DecodeWorker],
    policy: str = "sla_aware",
) -> SimulationReport:
    """Simulate disaggregated prefill-to-decode routing across mixed-priority requests."""
    if not requests:
        raise RouterConfigError("requests must be non-empty")
    if not prefill_pool or not decode_pool:
        raise RouterConfigError("Both prefill_pool and decode_pool must be non-empty")
    if policy not in VALID_POLICIES:
        raise RouterConfigError(f"Invalid policy '{policy}'. Choose from {sorted(VALID_POLICIES)}")

    p_pool, d_pool = _clone_pools(prefill_pool, decode_pool)

    # Order arrivals; for sla_aware, break simultaneous arrival ties by priority.
    if policy == "sla_aware":
        ordered = sorted(
            requests,
            key=lambda r: (r.arrival_ms, VALID_PRIORITIES[r.priority], r.prompt_tokens),
        )
    else:
        ordered = sorted(requests, key=lambda r: r.arrival_ms)

    traces: List[RequestTrace] = []
    for idx, req in enumerate(ordered):
        p_worker = _pick_prefill_worker(p_pool, req, policy, idx)
        prefill_start = max(req.arrival_ms, p_worker.available_at_ms)
        prefill_queue_ms = prefill_start - req.arrival_ms
        prefill_compute_ms = (req.prompt_tokens / p_worker.prefill_tok_per_sec) * 1000.0
        prefill_end = prefill_start + prefill_compute_ms
        p_worker.available_at_ms = prefill_end
        p_worker.assigned_requests += 1
        p_worker.processed_tokens += req.prompt_tokens

        total_kv_tokens = req.prompt_tokens + req.expected_output_tokens
        kv_mb = compute_kv_cache_mb(total_kv_tokens, req.kv_bytes_per_token)
        prompt_kv_mb = compute_kv_cache_mb(req.prompt_tokens, req.kv_bytes_per_token)
        # Convert MiB to gigabits (MiB * 8 * 1024^2 / 1e9) over link Gbps -> ms
        kv_bits = prompt_kv_mb * 1024.0 * 1024.0 * 8.0
        kv_transfer_ms = (kv_bits / (p_worker.kv_transfer_gbps * 1e9)) * 1000.0 + 0.35
        kv_ready_ms = prefill_end + kv_transfer_ms

        d_worker = _pick_decode_worker(d_pool, req, kv_mb, kv_ready_ms, policy, idx)
        _release_finished_slots(d_worker, kv_ready_ms)
        if len(d_worker.slot_free_times_ms) < d_worker.max_concurrent_slots:
            decode_start = kv_ready_ms
        else:
            decode_start = min(d_worker.slot_free_times_ms)
            _release_finished_slots(d_worker, decode_start)

        decode_queue_ms = max(0.0, decode_start - kv_ready_ms)
        active_batch = len(d_worker.slot_free_times_ms) + 1
        contention = 1.0 + 0.08 * max(0, active_batch - 1)
        tpot_ms = (1000.0 / d_worker.decode_tok_per_sec) * contention
        ttft_ms = (decode_start + tpot_ms) - req.arrival_ms
        decode_duration_ms = tpot_ms * req.expected_output_tokens
        decode_end = decode_start + decode_duration_ms
        total_latency_ms = decode_end - req.arrival_ms

        d_worker.slot_free_times_ms.append(decode_end)
        d_worker.assigned_requests += 1
        d_worker.generated_tokens += req.expected_output_tokens
        d_worker.kv_used_mb = max(d_worker.kv_used_mb, kv_mb)

        ttft_ok = ttft_ms <= req.ttft_sla_ms
        tpot_ok = tpot_ms <= req.tpot_sla_ms
        traces.append(
            RequestTrace(
                request_id=req.request_id,
                priority=req.priority,
                prefill_worker=p_worker.worker_id,
                decode_worker=d_worker.worker_id,
                kv_cache_mb=round(kv_mb, 3),
                prefill_queue_ms=round(prefill_queue_ms, 3),
                prefill_compute_ms=round(prefill_compute_ms, 3),
                kv_transfer_ms=round(kv_transfer_ms, 3),
                decode_queue_ms=round(decode_queue_ms, 3),
                ttft_ms=round(ttft_ms, 3),
                tpot_ms=round(tpot_ms, 3),
                total_latency_ms=round(total_latency_ms, 3),
                ttft_sla_met=ttft_ok,
                tpot_sla_met=tpot_ok,
                sla_met=ttft_ok and tpot_ok,
            )
        )

    ttfts = [t.ttft_ms for t in traces]
    tpots = [t.tpot_ms for t in traces]
    voice_ttfts = [t.ttft_ms for t in traces if t.priority == "voice"]
    sla_hits = sum(1 for t in traces if t.sla_met)

    summary = {
        "total_requests": float(len(traces)),
        "p50_ttft_ms": round(percentile(ttfts, 50.0), 3),
        "p95_ttft_ms": round(percentile(ttfts, 95.0), 3),
        "p99_ttft_ms": round(percentile(ttfts, 99.0), 3),
        "voice_p99_ttft_ms": round(percentile(voice_ttfts, 99.0), 3),
        "p50_tpot_ms": round(percentile(tpots, 50.0), 3),
        "p99_tpot_ms": round(percentile(tpots, 99.0), 3),
        "sla_attainment_rate": round(sla_hits / len(traces), 4),
    }

    worker_stats: Dict[str, Dict[str, float]] = {}
    for w in p_pool:
        worker_stats[w.worker_id] = {
            "role": 0.0,  # 0=prefill
            "assigned_requests": float(w.assigned_requests),
            "processed_tokens": float(w.processed_tokens),
            "last_busy_ms": round(w.available_at_ms, 3),
        }
    for w in d_pool:
        worker_stats[w.worker_id] = {
            "role": 1.0,  # 1=decode
            "assigned_requests": float(w.assigned_requests),
            "generated_tokens": float(w.generated_tokens),
            "peak_kv_mb": round(w.kv_used_mb, 3),
        }

    return SimulationReport(
        policy=policy,
        traces=traces,
        summary=summary,
        worker_stats=worker_stats,
    )
