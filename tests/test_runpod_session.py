"""Exercise the paid path with simulated HTTPS responses only."""

from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from email.message import Message
from email.utils import format_datetime
from http.client import IncompleteRead
from io import StringIO
import json
import sys
import unittest
from unittest.mock import Mock, patch

from tools import runpod_session as session


class RunPodSessionTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 31, 23, 50, tzinfo=UTC)
        self.output = StringIO()
        self.enterContext(redirect_stdout(self.output))
        self.enterContext(patch.object(self.output, "isatty", return_value=True))
        self.enterContext(patch.object(sys.stdin, "isatty", return_value=True))
        self.enterContext(patch.object(sys, "argv", ["stride_gpu.py", "--deploy"]))
        self.answer = self.enterContext(patch("builtins.input", return_value="RENT 4090"))
        self.key = Mock(return_value=b"test-only")
        clock = self.enterContext(patch.object(session, "datetime", wraps=datetime))
        clock.now.return_value = self.now
        self.connection = self.enterContext(patch.object(session, "HTTPSConnection"))
        self.client = self.connection.return_value
        self.plan = session.pod_request(self.now)
        self.pod = dict(self.plan, id="trial", status="STARTING", cost=0.89, locked=False)
        self.pod["gpu"] = {"id": self.plan["gpu"]["id"], "count": 1}
        self.existing = {"pods": [], "pagination": {"hasNextPage": False}}
        self.queued = {"queuedPods": [], "pagination": {"hasNextPage": False}}

    def response(self, data, status=200):
        headers = Message()
        headers["Content-Type"] = "application/json"
        headers["Date"] = format_datetime(self.now, usegmt=True)
        response = Mock(headers=headers, status=status)
        response.read.return_value = json.dumps(data).encode()
        manager = Mock()
        manager.__enter__ = Mock(return_value=response)
        manager.__exit__ = Mock(return_value=False)
        return manager

    def simulate(self, *responses):
        self.client.getresponse.side_effect = [
            self.response(self.queued), self.response(self.existing), *responses,
        ]
        session.main(self.key)

    def test_preview_and_cancel_never_touch_keychain_or_network(self):
        with patch.object(sys, "argv", ["stride_gpu.py"]):
            session.main(self.key)
        self.assertIn("28-minute stop checked", self.output.getvalue())
        self.answer.assert_not_called()
        for answer in ("", "yes", "rent 4090"):
            self.answer.return_value = answer
            with self.assertRaisesRegex(SystemExit, "Cancelled"):
                session.main(self.key)
        self.key.assert_not_called()
        self.connection.assert_not_called()

    def test_unsafe_stop_or_queue_is_blocked_before_post(self):
        for change in ({"stopAt": None}, {"stopAt": "2027-01-01T00:19:00Z"}, {"queue": {}}):
            with self.subTest(change=change), patch.object(
                session, "pod_request", return_value=self.plan | change
            ):
                with self.assertRaisesRegex(SystemExit, "28-minute UTC stop"):
                    self.simulate()
        self.assertTrue(all(c.args[0] == "GET" for c in self.client.request.call_args_list))

    def test_refuse_redirected_input(self):
        with patch.object(sys.stdin, "isatty", return_value=False):
            with self.assertRaisesRegex(SystemExit, "interactive"):
                session.main(self.key)
        self.key.assert_not_called()
        self.connection.assert_not_called()

    def test_status_only_uses_get_and_hides_sensitive_values(self):
        self.existing["pods"] = [self.pod | {"env": {"private": "test-only"}},
                                 {"name": "unrelated", "status": "RUNNING"}]
        self.queued["queuedPods"] = [{"name": "stride-gpu", "resolvedAt": None}]
        with patch.object(sys, "argv", ["stride_gpu.py", "--status"]):
            self.simulate()
        self.answer.assert_not_called()
        self.assertEqual([c.args for c in self.client.request.call_args_list],
                         [("GET", "/v2/queued-pods"), ("GET", "/v2/pods")])
        self.assertIn("matching Pods 1 | pending queue True", self.output.getvalue())
        self.assertIn("STARTING | stopAt 2027-01-01T00:18:00+00:00", self.output.getvalue())
        self.assertNotIn("test-only", self.output.getvalue())
        self.assertNotIn("unrelated", self.output.getvalue())

    def test_no_queued_or_existing_pod(self):
        self.queued["queuedPods"] = [{"name": "stride-gpu", "resolvedAt": "2026-12-01T00:00:00Z"}]
        with patch.object(sys, "argv", ["stride_gpu.py", "--status"]):
            self.simulate()
        self.assertIn("matching Pods 0 | pending queue False", self.output.getvalue())

    def test_partial_inventory_never_reports_all_clear(self):
        self.existing["pagination"]["hasNextPage"] = True
        with patch.object(sys, "argv", ["stride_gpu.py", "--status"]):
            with self.assertRaisesRegex(SystemExit, "Status unverified"):
                self.simulate()
        self.assertNotIn("matching Pods 0", self.output.getvalue())

    def test_error_hints_keep_private_data_out_of_output(self):
        for detail, expected in (
            ({"detail": "No instances available (test-only)"}, "no matching capacity"),
            ({"code": "NO_GPUS_AVAILABLE", "detail": "test-only"}, "no matching capacity"),
            ({"errors": ["gpu.minCudaVersion rejected test-only"]}, "minCudaVersion"),
            ({"detail": "invalid stopAt test-only"}, "stopAt"),
            ({"detail": "test-only supports this operation"}, "HTTP 400. Do not retry"),
            ({"detail": "test-only"}, "HTTP 400. Do not retry"),
        ):
            with self.subTest(detail=detail):
                self.client.request.reset_mock()
                reply = self.response(detail, 400)
                reply.__enter__.return_value.headers.replace_header("Content-Type", "application/problem+json")
                with self.assertRaisesRegex(SystemExit, expected) as error:
                    self.simulate(reply)
                self.assertNotIn("test-only", str(error.exception) + self.output.getvalue())
                self.assertEqual(self.client.request.call_count, 3)

    def test_incomplete_problem_keeps_status_and_safe_support_context(self):
        reply = self.response({}, 400)
        reply.__enter__.return_value.read.side_effect = IncompleteRead(b"test-only")
        with self.assertRaisesRegex(SystemExit, "HTTP 400") as error:
            self.simulate(reply)
        self.assertIn("POST /v2/pods at 2026-12-31T23:50:00+00:00", str(error.exception))
        self.assertNotIn("test-only", str(error.exception))
        self.assertEqual(self.client.request.call_count, 3)

    def test_no_second_rental(self):
        for inventory in (self.queued["queuedPods"], self.existing["pods"]):
            inventory.append({"name": "stride-gpu", "resolvedAt": None})
            with self.assertRaisesRegex(SystemExit, "already exists"):
                self.simulate()
            inventory.clear()
        self.assertTrue(all(c.args[0] == "GET" for c in self.client.request.call_args_list))

    def test_read_back_the_actual_deadline(self):
        self.pod["stopAt"] = "2026-12-31T16:18:00-08:00"
        self.simulate(self.response({"id": "trial"}, 201), self.response(self.pod))
        calls = self.client.request.call_args_list
        self.assertEqual([c.args for c in calls], [
            ("GET", "/v2/queued-pods"), ("GET", "/v2/pods"),
            ("POST", "/v2/pods"), ("GET", "/v2/pods/trial"),
        ])
        self.assertTrue(all(c.args == ("api.runpod.io",) for c in self.connection.call_args_list))
        self.assertEqual(json.loads(calls[2].kwargs["body"]), self.plan)
        self.assertIn("Idempotency-Key", calls[2].kwargs["headers"])
        self.assertIn("VERIFIED: stopAt 2027-01-01T00:18:00Z", self.output.getvalue())
        self.assertNotIn("test-only", self.output.getvalue())

    def test_never_retry_ambiguous_create_or_use_invalid_id(self):
        for result in (TimeoutError(), self.response({"id": "../other"}, 201),
                       self.response({"message": "test-only"}, 403)):
            self.client.request.reset_mock()
            with self.assertRaisesRegex(SystemExit, "Do not retry") as error:
                self.simulate(result)
            self.assertNotIn("test-only", str(error.exception))
            self.assertEqual(self.client.request.call_count, 3)

    def test_emergency_stop_uses_only_created_id_and_checks_state(self):
        for change in ({"stopAt": None}, {"stopAt": "2027-01-01T00:19:00Z"},
                       {"stopAt": "2027-01-01T00:18:00"}, {"cost": 0.91},
                       {"id": "other"}, {"ports": ["22/tcp", "8888/http"]},
                       {"mounts": {"persistent": {"size": 30}}}, {"locked": True}):
            with self.subTest(change=change), self.assertRaisesRegex(SystemExit, "stop confirmed"):
                self.simulate(self.response({"id": "trial"}, 201),
                              self.response(self.pod | change), self.response({}),
                              self.response({"id": "trial", "status": "EXITED"}))
            action, check = self.client.request.call_args_list[-2:]
            self.assertEqual(action.args, ("POST", "/v2/pods/trial/action"))
            self.assertEqual(json.loads(action.kwargs["body"]), {"action": "stop"})
            self.assertEqual(check.args, ("GET", "/v2/pods/trial"))
        self.assertNotIn("VERIFIED", self.output.getvalue())

    def test_lost_verification_and_failed_stop_require_manual_action(self):
        with self.assertRaisesRegex(SystemExit, "Stop unconfirmed"):
            self.simulate(self.response({"id": "trial"}, 201), TimeoutError(), TimeoutError(),
                          self.response(self.pod))
        self.assertEqual(self.client.request.call_args_list[-2].args, ("POST", "/v2/pods/trial/action"))
        self.assertEqual(self.client.request.call_args.args, ("GET", "/v2/pods/trial"))

    def test_read_back_stop_even_if_stop_response_was_lost(self):
        with self.assertRaisesRegex(SystemExit, "stop confirmed"):
            self.simulate(self.response({"id": "trial"}, 201), TimeoutError(), TimeoutError(),
                          self.response({"id": "trial", "status": "EXITED"}))

    def test_clock_skew_aborts_before_create(self):
        self.now -= timedelta(minutes=5)
        with self.assertRaisesRegex(SystemExit, "clock"):
            self.simulate()
        self.assertEqual(self.client.request.call_count, 2)
