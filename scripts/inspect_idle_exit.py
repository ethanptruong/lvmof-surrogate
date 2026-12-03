"""Read one known staging machine's archived exit fields without waking it.

The Machines API documents include_deleted=true on the list endpoint:
https://docs.fly.io/machines/api/machines-resource/#list-machines
Only GET requests are issued. Raw responses, errors, configs, names, IDs,
environment variables, source, and workbook contents never reach CI output.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request

APP = "mof-compass"
OWNER_KEY = "compass-repair-smoke"
MAX_BYTES = 8 * 1024 * 1024
MAX_EVENTS = 40
INTEGER_FIELDS = ("exit_code", "guest_exit_code", "signal", "guest_signal")
BOOLEAN_FIELDS = ("oom_killed", "requested_stop", "restarting")
EVENT_TYPES = {"launch", "start", "stop", "exit", "destroy", "update", "restart", "suspend", "resume"}
STATES = {"created", "starting", "started", "stopping", "stopped", "destroying", "destroyed", "suspended", "failed"}


class InspectionError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def emit(**fields):
    print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


def owner_for_run(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", value):
        raise InspectionError("invalid_prior_run")
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def machine_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{10,32}", value):
        raise InspectionError("invalid_stage_id")
    return value


def get_json(path):
    # No caller-selectable hostname or method. Redirects cannot forward a token.
    if path != "/machines?include_deleted=true" and not re.fullmatch(r"/machines/[a-f0-9]{10,32}", path):
        raise InspectionError("invalid_read_path")
    token = os.environ.get("FLY_API_TOKEN")
    if not token:
        raise InspectionError("missing_token")
    request = urllib.request.Request(
        "https://api.machines.dev/v1/apps/" + APP + path,
        headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=25) as response:
            raw = response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        code = exc.code if type(exc.code) is int and 100 <= exc.code <= 599 else 0
        raise InspectionError("api_http_" + str(code)) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise InspectionError("api_unavailable") from None
    if len(raw) > MAX_BYTES:
        raise InspectionError("api_response_too_large")
    try:
        return json.loads(raw)
    except (ValueError, UnicodeError):
        raise InspectionError("api_invalid_json") from None


def select_machine(machines, owner, target_id=None):
    if not isinstance(machines, list):
        raise InspectionError("invalid_archive_response")
    if target_id is not None:
        machine_id(target_id)
    matches = []
    for item in machines:
        if not isinstance(item, dict):
            continue
        config = item.get("config")
        metadata = config.get("metadata") if isinstance(config, dict) else None
        recorded_owner = metadata.get(OWNER_KEY) if isinstance(metadata, dict) else None
        selected = item.get("id") == target_id if target_id is not None else recorded_owner == owner
        if selected:
            if recorded_owner is not None and recorded_owner != owner:
                raise InspectionError("stage_owner_conflict")
            machine_id(item.get("id"))
            matches.append((item, recorded_owner == owner))
    if len(matches) != 1:
        raise InspectionError("stage_missing" if not matches else "stage_ambiguous")
    return matches[0]


def safe_timestamp(value):
    """Preserve a timestamp's original numeric/string type; reject arbitrary text."""
    if type(value) is int and 0 <= value < 2**63:
        return value
    if type(value) is float and math.isfinite(value) and 0 <= value <= 2**53:
        return value
    if isinstance(value, str) and len(value) <= 40 and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?(?:Z|[+-][0-9]{2}:[0-9]{2})", value
    ):
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            return value
        except ValueError:
            pass
    return None


def value_type(value):
    return {int: "integer", float: "number", str: "string", bool: "boolean", type(None): "null"}.get(type(value), "structured")


def sanitize_machine(item, *, owner_verified, source):
    events = item.get("events")
    if not isinstance(events, list):
        events = []
    records = []
    for index, event in enumerate(events[:MAX_EVENTS]):
        if not isinstance(event, dict):
            continue
        request = event.get("request")
        if not isinstance(request, dict):
            continue
        monitor = request.get("MonitorEvent")
        containers = [("direct", request)]
        if isinstance(monitor, dict):
            containers.append(("MonitorEvent", monitor))
        for location, container in containers:
            if "exit_event" not in container:
                continue
            value = container["exit_event"]
            record = {"event_index": index, "nesting": location, "payload_type": value_type(value)}
            event_type = event.get("type")
            record["event_type"] = event_type if isinstance(event_type, str) and event_type in EVENT_TYPES else "unknown"
            if "timestamp" in event:
                record["event_timestamp_type"] = value_type(event["timestamp"])
                record["event_timestamp"] = safe_timestamp(event["timestamp"])
            if isinstance(value, dict):
                invalid = []
                for name in INTEGER_FIELDS:
                    if name in value:
                        if type(value[name]) is int and -(2**31) <= value[name] < 2**31:
                            record[name] = value[name]
                        else:
                            invalid.append(name)
                for name in BOOLEAN_FIELDS:
                    if name in value:
                        if type(value[name]) is bool:
                            record[name] = value[name]
                        else:
                            invalid.append(name)
                if "exited_at" in value:
                    record["exited_at_type"] = value_type(value["exited_at"])
                    record["exited_at"] = safe_timestamp(value["exited_at"])
                    if type(value["exited_at"]) is int and 2**53 < value["exited_at"] < 2**63:
                        record["exited_at_decimal"] = str(value["exited_at"])
                    if record["exited_at"] is None:
                        invalid.append("exited_at")
                record["invalid_fields"] = invalid
            records.append(record)
    state = item.get("state")
    return {"status": "idle_exit_inspection", "source": source,
            "owner_verified": owner_verified,
            "machine_state": state if isinstance(state, str) and state in STATES else "unknown",
            "events_available": isinstance(item.get("events"), list),
            "events_scanned": min(len(events), MAX_EVENTS),
            "events_truncated": len(events) > MAX_EVENTS, "exit_records": records}


def run():
    owner = owner_for_run(os.environ.get("COMPASS_INSPECT_PRIOR_RUN"))
    target_id = os.environ.get("COMPASS_INSPECT_MACHINE_ID") or None
    if target_id is not None:
        machine_id(target_id)
    item, verified = select_machine(get_json("/machines?include_deleted=true"), owner, target_id)
    report = sanitize_machine(item, owner_verified=verified, source="archive_list")
    emit(**report)
    if not report["exit_records"]:
        # A detail GET is also read-only. Some list responses omit event history.
        detail = get_json("/machines/" + machine_id(item["id"]))
        detail, verified = select_machine([detail], owner, item["id"])
        report = sanitize_machine(detail, owner_verified=verified, source="machine_detail")
        emit(**report)
    if not report["exit_records"]:
        raise InspectionError("archived_exit_unavailable")


def self_test():
    import unittest
    from unittest.mock import patch

    class Tests(unittest.TestCase):
        def fixture(self, value):
            return {"id": "0123456789abcd", "state": "destroyed", "config": {"env": {"secret": "PRIVATE"}},
                    "events": [{"type": "exit", "timestamp": 1796323137293,
                                "request": {"MonitorEvent": {"exit_event": value, "secret": "PRIVATE"}}}]}

        def report(self, item):
            return sanitize_machine(item, owner_verified=True, source="archive_list")

        def test_numbers_flags_and_timestamp_preserved(self):
            record = self.report(self.fixture({"signal": -1, "guest_signal": -1, "exit_code": 0,
                "oom_killed": False, "exited_at": "2026-12-03T18:38:57.293Z"}))["exit_records"][0]
            self.assertEqual(record["signal"], -1)
            self.assertEqual(record["guest_signal"], -1)
            self.assertIs(record["oom_killed"], False)
            self.assertEqual(record["exited_at_type"], "string")
            self.assertNotIn("guest_exit_code", record)
            self.assertEqual(record["event_timestamp"], 1796323137293)

        def test_numeric_timestamp_retains_raw_type(self):
            for stamp in (1796323137293, 1796323137.293, 1796323137293000000):
                record = self.report(self.fixture({"exited_at": stamp}))["exit_records"][0]
                self.assertEqual(record["exited_at"], stamp)
                self.assertIs(type(record["exited_at"]), type(stamp))
                if type(stamp) is int and stamp > 2**53:
                    self.assertEqual(record["exited_at_decimal"], str(stamp))

        def test_private_and_invalid_values_are_not_printed(self):
            report = self.report(self.fixture({"signal": "PRIVATE", "oom_killed": "PRIVATE",
                "exited_at": "PRIVATE", "error": "PRIVATE", "config": {"token": "PRIVATE"}}))
            self.assertNotIn("PRIVATE", json.dumps(report))
            self.assertEqual(report["exit_records"][0]["invalid_fields"], ["signal", "oom_killed", "exited_at"])

        def test_both_nestings_and_order_are_retained(self):
            item = self.fixture({"signal": -1})
            item["events"][0]["request"]["exit_event"] = {"signal": 15}
            records = self.report(item)["exit_records"]
            self.assertEqual([(r["event_index"], r["nesting"], r["signal"]) for r in records],
                             [(0, "direct", 15), (0, "MonitorEvent", -1)])

        def test_bad_numeric_types_are_not_coerced(self):
            record = self.report(self.fixture({"signal": True, "guest_signal": 0.0,
                "oom_killed": 0, "exited_at": float("nan")}))["exit_records"][0]
            self.assertEqual(record["invalid_fields"], ["signal", "guest_signal", "oom_killed", "exited_at"])
            self.assertIsNone(record["exited_at"])

        def test_selection_rejects_conflicting_owner(self):
            item = self.fixture({})
            item["config"]["metadata"] = {OWNER_KEY: "other"}
            with self.assertRaisesRegex(InspectionError, "stage_owner_conflict"):
                select_machine([item], "expected", item["id"])

        def test_explicit_id_reads_archive_with_missing_metadata(self):
            item = self.fixture({})
            selected, verified = select_machine([{"id": "11111111111111"}, item], "expected", item["id"])
            self.assertIs(selected, item)
            self.assertFalse(verified)

        def test_owner_selection_and_ambiguity(self):
            item = self.fixture({})
            item["config"]["metadata"] = {OWNER_KEY: "expected"}
            self.assertTrue(select_machine([item], "expected")[1])
            with self.assertRaisesRegex(InspectionError, "stage_ambiguous"):
                select_machine([item, item], "expected")

        def test_event_count_is_bounded(self):
            item = self.fixture({"signal": -1})
            item["events"] *= 50
            report = self.report(item)
            self.assertEqual(len(report["exit_records"]), MAX_EVENTS)
            self.assertTrue(report["events_truncated"])

        def test_identifiers_and_read_paths_fail_closed(self):
            for value in (None, "../PRIVATE", "47172040034-1\n"):
                with self.assertRaises(InspectionError):
                    owner_for_run(value)
            with self.assertRaises(InspectionError):
                get_json("/machines/anything/start")

        def test_transport_is_get_only_and_errors_are_redacted(self):
            with patch.dict(os.environ, {"FLY_API_TOKEN": "PRIVATE"}), patch("urllib.request.build_opener") as build:
                response = build.return_value.open.return_value.__enter__.return_value
                response.read.return_value = b"[]"
                self.assertEqual(get_json("/machines?include_deleted=true"), [])
                request = build.return_value.open.call_args.args[0]
                self.assertEqual(request.get_method(), "GET")
                self.assertIsNone(request.data)
                self.assertIsInstance(build.call_args.args[0], NoRedirect)
                build.return_value.open.side_effect = urllib.error.URLError("PRIVATE")
                with self.assertRaisesRegex(InspectionError, "^api_unavailable$"):
                    get_json("/machines?include_deleted=true")

    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        raise SystemExit(self_test())
    try:
        if sys.argv[1:]:
            raise InspectionError("invalid_arguments")
        run()
    except InspectionError as exc:
        emit(status="idle_exit_inspection_failed", code=str(exc))
        raise SystemExit(1) from None
    except Exception:
        emit(status="idle_exit_inspection_failed", code="inspection_exception")
        raise SystemExit(1) from None
