import unittest
from datetime import UTC, datetime, timedelta

from tools.runpod_plan import pod_request


class RunPodPlanTests(unittest.TestCase):
    def test_deadline_is_in_utc_even_across_midnight(self):
        start = datetime.fromisoformat("2026-12-31T15:50:00-08:00")
        plan = pod_request(start)
        self.assertEqual(plan["stopAt"], "2027-01-01T00:18:00Z")
        later = start + timedelta(minutes=5)
        self.assertEqual(pod_request(later)["stopAt"], "2027-01-01T00:23:00Z")

    def test_rejects_ambiguous_local_time(self):
        with self.assertRaises(ValueError):
            pod_request(datetime(2026, 12, 31))

    def test_one_gpu_ssh_only_no_queue_or_persistent_disk(self):
        plan = pod_request(datetime(2026, 12, 31, tzinfo=UTC))
        self.assertEqual(plan["gpu"]["count"], 1)
        self.assertEqual(plan["gpu"]["id"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(plan["cloud"], "SECURE")
        self.assertEqual(plan["disk"], 50)
        self.assertEqual(plan["mounts"], {})
        self.assertNotIn("queue", plan)
        self.assertNotIn("env", plan)
        self.assertEqual(plan["ports"], ["22/tcp"])
        self.assertTrue(plan["startSsh"])
        self.assertFalse(plan["startJupyter"])
