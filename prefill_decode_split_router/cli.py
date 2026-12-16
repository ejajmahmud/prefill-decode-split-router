"""CLI entrypoint for Prefill Decode Split Router."""
import argparse
import json
import sys
from typing import List, Optional

from .core import (
    DecodeWorker,
    InferenceRequest,
    PrefillWorker,
    RouterConfigError,
    simulate_disaggregated_routing,
)


def _build_demo_workload() -> List[InferenceRequest]:
    return [
        InferenceRequest("batch-rag-1", 12000, 128, priority="batch", arrival_ms=0.0, ttft_sla_ms=1200.0, tpot_sla_ms=60.0),
        InferenceRequest("voice-turn-1", 640, 48, priority="voice", arrival_ms=2.0, ttft_sla_ms=180.0, tpot_sla_ms=25.0),
        InferenceRequest("voice-turn-2", 512, 40, priority="voice", arrival_ms=8.0, ttft_sla_ms=180.0, tpot_sla_ms=25.0),
        InferenceRequest("chat-code-1", 4096, 180, priority="interactive", arrival_ms=12.0, ttft_sla_ms=450.0, tpot_sla_ms=35.0),
        InferenceRequest("batch-eval-2", 8192, 96, priority="batch", arrival_ms=15.0, ttft_sla_ms=1200.0, tpot_sla_ms=60.0),
        InferenceRequest("voice-turn-3", 720, 52, priority="voice", arrival_ms=20.0, ttft_sla_ms=180.0, tpot_sla_ms=25.0),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Disaggregated prefill/decode routing SLA simulator")
    parser.add_argument("--demo", action="store_true", help="Run built-in mixed voice/RAG/batch simulation")
    parser.add_argument("--policy", default="sla_aware", choices=["sla_aware", "least_queue", "round_robin"])
    parser.add_argument("--prefill-workers", type=int, default=2)
    parser.add_argument("--decode-workers", type=int, default=2)
    parser.add_argument("--input-json", help="Optional JSON file containing list of inference requests")
    args = parser.parse_args(argv)

    try:
        if args.prefill_workers <= 0 or args.decode_workers <= 0:
            raise RouterConfigError("Worker counts must be positive")
        prefill_pool = [
            PrefillWorker(f"prefill-{i}", prefill_tok_per_sec=18000.0, kv_transfer_gbps=200.0)
            for i in range(args.prefill_workers)
        ]
        decode_pool = [
            DecodeWorker(f"decode-{i}", decode_tok_per_sec=140.0, kv_capacity_mb=8192.0, max_concurrent_slots=8)
            for i in range(args.decode_workers)
        ]

        if args.input_json:
            with open(args.input_json, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            requests = [InferenceRequest(**item) for item in raw]
        elif args.demo:
            requests = _build_demo_workload()
        else:
            requests = _build_demo_workload()

        report = simulate_disaggregated_routing(requests, prefill_pool, decode_pool, policy=args.policy)
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (OSError, json.JSONDecodeError, TypeError, RouterConfigError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
