"""One user-confirmed M6.1 CUDA rental. The local entry point supplies Keychain access."""

import argparse
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import partial
from http.client import HTTPException, HTTPSConnection
import json
import os
import re
import ssl
import sys

from tools.runpod_plan import POD_NAME, pod_request


class SessionError(Exception):
    """A diagnostic that is safe to show without exposing the API response."""


def checked_plan(start: datetime) -> dict:
    """Use the same deadline check for the offline rehearsal and the paid path."""
    start = start.replace(microsecond=0)
    plan = pod_request(start)
    expected = (start.astimezone(UTC) + timedelta(minutes=28)).isoformat().replace("+00:00", "Z")
    if plan.get("stopAt") != expected or "queue" in plan:
        raise SessionError("Expected a 28-minute UTC stop with no queue.")
    return plan


def rejection_hint(response) -> str:
    """Classify a problem document locally. Error text may echo request values."""
    try:
        problem = json.loads(response.read(16_384))
    except (HTTPException, OSError, ValueError, RecursionError):
        return ""
    if not isinstance(problem, dict):
        return ""
    fields = [problem.get(k) for k in ("code", "title", "detail")]
    if isinstance(problem.get("errors"), list):
        fields.extend(problem["errors"])
    message = " ".join(s for s in fields if isinstance(s, str)).lower().replace("_", " ")
    capacity_phrases = (
        "no instances", "no gpu available", "no gpus available", "no available gpu",
        "no available instances", "no longer any instances", "no capacity",
        "out of capacity", "insufficient capacity", "no matching machines",
    )
    if any(phrase in message for phrase in capacity_phrases):
        return " RunPod reports no matching capacity."
    # Only emit known field names, never provider text, identifiers or submitted values.
    known = ("stopAt", "queue", "minCudaVersion", "allowedCudaVersions", "gpu",
             "cloud", "image", "ports", "mounts", "disk", "idempotency")
    mentioned = [name for name in known if re.search(rf"\b{name.lower()}\b", message)]
    if mentioned:
        return " RunPod mentions " + ", ".join(mentioned) + "."
    return ""


def request(key: bytes, path: str, body: dict | None = None) -> dict:
    """Use only RunPod v2 over HTTPS. Never print response bodies or follow redirects."""
    headers = {"Authorization": b"Bearer " + key}
    creating = path == "/pods" and body is not None
    if creating:
        # One trial. Even concurrent submissions share RunPod's 24-hour duplicate guard.
        headers["Idempotency-Key"] = "stride-m61-first-4090"
    if body is not None:
        headers["Content-Type"] = "application/json"
    conn = HTTPSConnection("api.runpod.io", timeout=12, context=ssl.create_default_context())
    try:
        data = json.dumps(body).encode() if body is not None else None
        conn.request("POST" if data else "GET", "/v2" + path, body=data, headers=headers)
        with conn.getresponse() as response:
            if response.status != (201 if creating else 200):
                hint = rejection_hint(response) if creating and response.status in (400, 422) else ""
                raise SessionError(f"RunPod returned HTTP {response.status}.{hint}")
            if response.headers.get_content_type() != "application/json":
                raise SessionError("Unexpected RunPod response.")
            if path == "/pods" and not creating:
                # A fast local clock would put the absolute stop time too far ahead.
                server = parsedate_to_datetime(response.headers["Date"])
                if abs((datetime.now(UTC) - server).total_seconds()) > 15:
                    raise SessionError("Check the Mac's clock before renting.")
            return json.loads(response.read())
    finally:
        conn.close()


def inventory(call) -> tuple[list[dict], bool]:
    """Return only Stride's Pods and whether a matching order is pending."""
    pending = False
    pods = []
    for path, field in (("/queued-pods", "queuedPods"), ("/pods", "pods")):
        result = call(path)
        if result["pagination"]["hasNextPage"] is not False:
            raise SessionError("Incomplete Pod inventory. Check the console.")
        for pod in result[field]:
            if pod["name"] != POD_NAME:
                continue
            if field == "pods":
                pods.append(pod)
            elif not pod["resolvedAt"]:
                pending = True
    return pods, pending


def show_status(call) -> None:
    pods, pending = inventory(call)
    print(f"READ ONLY | {POD_NAME} | matching Pods {len(pods)} | pending queue {pending}")
    for pod in pods:
        state = pod["status"]
        if state not in ("PROVISIONING", "STARTING", "RUNNING", "EXITED", "ERROR", "TERMINATED"):
            state = "UNKNOWN"
        stop = "none"
        if pod.get("stopAt"):
            stop = datetime.fromisoformat(pod["stopAt"]).isoformat()
        print(f"{state} | stopAt {stop}")


def verify(pod: dict, expected: dict, pod_id: str) -> datetime:
    if not pod.get("stopAt"):
        raise SessionError("No scheduled stop.")
    deadline = datetime.fromisoformat(pod["stopAt"])
    if deadline != datetime.fromisoformat(expected["stopAt"]) or deadline <= datetime.now(UTC):
        raise SessionError("Stop time mismatch.")
    if pod["id"] != pod_id or pod["status"] not in ("PROVISIONING", "STARTING", "RUNNING"):
        raise SessionError("Unexpected Pod identity or state.")
    for field in ("name", "cloud", "image", "ports", "disk"):
        if pod[field] != expected[field]:
            raise SessionError("Unexpected configuration.")
    if any(pod["mounts"].values()) or pod["locked"] is not False:
        raise SessionError("Unexpected storage or lock.")
    if any(pod["gpu"][field] != expected["gpu"][field] for field in ("id", "count")):
        raise SessionError("Unexpected GPU.")
    # The API's cost is compute only. The quote adds $0.007/h for the 50 GB disk.
    if type(pod["cost"]) not in (int, float) or not 0 < pod["cost"] <= 0.89:
        raise SessionError("Unexpected compute rate.")
    return deadline


def emergency_stop(call, pod_id: str) -> bool:
    path = "/pods/" + pod_id
    try:
        call(path + "/action", {"action": "stop"})
    except (Exception, KeyboardInterrupt):
        # Even a lost response may mean the stop went through.
        pass
    try:
        pod = call(path)
        return pod["id"] == pod_id and pod["status"] in ("EXITED", "TERMINATED")
    except (Exception, KeyboardInterrupt):
        return False


def deploy(call) -> None:
    pods, pending = inventory(call)
    if pods or pending:
        raise SessionError("A matching Pod already exists or is queued. Check the console.")
    start = datetime.now(UTC).replace(microsecond=0)
    plan = checked_plan(start)
    print(f"Submitting once at {start.isoformat()} | requested stop {plan['stopAt']}", flush=True)
    try:
        pod_id = call("/pods", plan)["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pod_id):
            raise ValueError("Invalid Pod ID")
    except (Exception, KeyboardInterrupt) as error:
        detail = str(error) if isinstance(error, SessionError) else "No confirmed Pod ID."
        raise SystemExit(
            f"{detail} Do not retry. Check RunPod → Pods now and stop any new stride-gpu.\n"
            f"For RunPod support: POST /v2/pods at {start.isoformat()}."
        ) from None

    try:
        pod = call("/pods/" + pod_id)
        deadline = verify(pod, plan, pod_id)
    except (Exception, KeyboardInterrupt) as error:
        # Only the ID returned by this create is eligible for an emergency stop.
        stopped = emergency_stop(call, pod_id)
        detail = str(error) if isinstance(error, SessionError) else "Verification failed."
        if stopped:
            raise SystemExit(f"{detail} Emergency stop confirmed. Check storage.") from None
        raise SystemExit(
            f"ALERT: {detail} Stop unconfirmed. Open RunPod → Pods → stride-gpu "
            "and click Stop immediately. Do not retry."
        ) from None

    print(f"VERIFIED: stopAt {plan['stopAt']} | 28 minutes from submission")
    print(f"Local stop target {deadline.astimezone().isoformat()} | {pod['status']} | "
          f"GPU ${pod['cost']:.2f}/h plus temporary disk")
    print("Stop early when done. Confirm EXITED in RunPod → Pods.")


def main(read_key) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--deploy", action="store_true", help="prompt for a paid GPU rental")
    mode.add_argument("--status", action="store_true", help="read Stride's Pods and queue only")
    args = parser.parse_args()
    if args.status:
        os.environ.pop("SSLKEYLOGFILE", None)
        try:
            show_status(partial(request, read_key()))
        except (Exception, KeyboardInterrupt):
            raise SystemExit("Status unverified. Check RunPod → Pods. Do not retry deployment.") from None
        return
    if not args.deploy:
        try:
            plan = checked_plan(datetime.now(UTC))
        except SessionError as error:
            raise SystemExit(f"Offline check failed. {error}") from None
        print("OFFLINE ONLY | 28-minute stop checked | No Keychain access, no Pod, no timer.")
        print(json.dumps(plan, indent=2))
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SystemExit("Deployment requires an interactive terminal.")
    print("PAID: one Secure Cloud RTX 4090, SSH only, 50 GB temporary disk.")
    print("Confirm the console still quotes $0.90/h total. The API checks GPU cost after creation.")
    print("28-minute stop target, about $0.45 for 30 minutes. No guaranteed spending cap.")
    try:
        if input("Type RENT 4090 to start billing or press Enter to cancel: ") != "RENT 4090":
            raise SystemExit("Cancelled before Keychain access.")
        os.environ.pop("SSLKEYLOGFILE", None)
        deploy(partial(request, read_key()))
    except SessionError as error:
        raise SystemExit(f"Preflight failed. {error} No create request sent.") from None
    except (Exception, KeyboardInterrupt):
        raise SystemExit("Check failed or interrupted. Check Pods before retrying.") from None
