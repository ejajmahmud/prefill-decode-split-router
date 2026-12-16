"""Unit tests for prefill_decode_split_router."""
import io
import json
import unittest
from contextlib import redirect_stdout

from prefill_decode_split_router import (
    DecodeWorker,
    InferenceRequest,
    PrefillWorker,
    RouterConfigError,
    compute_kv_cache_mb,
    simulate_disaggregated_routing,
)
from prefill_decode_split_router.cli import main


class TestPrefillDecodeSplitRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.prefill = [
            PrefillWorker("p0", prefill_tok_per_sec=20000.0, kv_transfer_gbps=200.0),
            PrefillWorker("p1", prefill_tok_per_sec=20000.0, kv_transfer_gbps=200.0),
        ]
        self.decode = [
            DecodeWorker("d0", decode_tok_per_sec=160.0, kv_capacity_mb=4096.0, max_concurrent_slots=4),
            DecodeWorker("d1", decode_tok_per_sec=160.0, kv_capacity_mb=4096.0, max_concurrent_slots=4),
        ]

    def test_sla_aware_prioritizes_voice_over_batch_at_same_arrival(self) -> None:
        reqs = [
            InferenceRequest("batch-1", 10000, 100, priority="batch", arrival_ms=0.0, ttft_sla_ms=1000.0, tpot_sla_ms=40.0),
            InferenceRequest("voice-1", 500, 40, priority="voice", arrival_ms=0.0, ttft_sla_ms=150.0, tpot_sla_ms=20.0),
        ]
        report = simulate_disaggregated_routing(reqs, self.prefill, self.decode, policy="sla_aware")
        self.assertEqual(report.traces[0].request_id, "voice-1")
        self.assertTrue(report.traces[0].sla_met)
        self.assertEqual(report.summary["total_requests"], 2.0)

    def test_kv_cache_calculation_and_slot_contention(self) -> None:
        kv_mb = compute_kv_cache_mb(1024, 131072)
        self.assertAlmostEqual(kv_mb, 128.0, places=3)
        reqs = [
            InferenceRequest(f"r-{i}", 512, 32, priority="interactive", arrival_ms=0.0)
            for i in range(6)
        ]
        report = simulate_disaggregated_routing(reqs, self.prefill, [self.decode[0]], policy="least_queue")
        self.assertEqual(len(report.traces), 6)
        self.assertGreater(report.summary["p99_ttft_ms"], 0.0)

    def test_error_handling_for_oversized_kv_or_bad_config(self) -> None:
        huge = [InferenceRequest("huge", 40000, 1000, kv_bytes_per_token=262144)]
        with self.assertRaises(RouterConfigError):
            simulate_disaggregated_routing(huge, self.prefill, self.decode)
        with self.assertRaises(RouterConfigError):
            simulate_disaggregated_routing([], self.prefill, self.decode)
        with self.assertRaises(RouterConfigError):
            simulate_disaggregated_routing(
                [InferenceRequest("ok", 100, 10)], self.prefill, self.decode, policy="unknown"
            )

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["--demo", "--policy", "sla_aware"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["policy"], "sla_aware")
        self.assertIn("p99_ttft_ms", payload["summary"])
        self.assertEqual(len(payload["traces"]), 6)


if __name__ == "__main__":
    unittest.main()
