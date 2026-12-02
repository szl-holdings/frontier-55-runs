"""FA4/TK-style portability receipts for the frontier-55 promotion gate engine.

The engine of this repo is the deterministic promotion gate
(``kit/promotion/gate_promotion.py``): it vets a run directory and renders a
fail-closed promotion verdict (paired-bootstrap lower bounds vs frozen
comparators, regression checks, fabrication audit, rule-of-three bound). A
portability receipt records PARITY of the same provider-attempt bundle (a
deterministic synthetic run directory) replayed by a candidate gate against
the reference gate over the verdict split — rc, vet-fail code, verdict,
fail reasons, fabrication count, audit count, bootstrap lower bounds,
rule-of-three bound, audit-sample note.

Contract (canonical FA4/TK absorb pattern, adapted to this repo's engine):

- ``sign`` recomputes the reference IN-PACKAGE by running the gate on the
  bundle and COMPUTES the verdict: exact field-by-field equality over the
  verdict split is ``PASS``; a mismatch is an honest ``FAIL`` that is always
  allowed. No caller can stamp a verdict — ``sign`` accepts no verdict
  argument and the verdict is never read from the candidate side.
- Receipts hash-chain on ``prev_hash`` (genesis = 64 zeros) with a
  whole-record canonical-JSON sha256, reusing the gate's own
  ``canonical_json_bytes`` idiom.
- ``verify_receipts`` is fail-closed and probe-free: it re-renders the bundle
  from the receipt's spec, re-runs the reference gate, recomputes parity and
  verdict, and refuses any inconsistency, on any host.
- ``strict_load_receipts`` refuses duplicate JSON keys, NaN and Infinity.
- Machine probes measure cpu and ram honestly; anything unmeasurable is
  ``UNAVAILABLE``, never guessed. Timing is REPORTED and never gates.
- Stdlib only, no network, no model calls. Never speed-as-correctness: a
  portability receipt proves verdict parity, not performance, and it
  authorizes no promotion — every promotion decision stays owner-gated.
"""
import hashlib
import json
import os
import tempfile

try:
    import gate_promotion as gate
except ImportError:  # loaded from a different working directory
    import importlib.util

    _ENGINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "gate_promotion.py")
    _spec = importlib.util.spec_from_file_location("gate_promotion", _ENGINE_PATH)
    gate = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(gate)

PORTABILITY_SCHEMA = "szl.f55.portability/v1"
REFERENCE_ENGINE = "frontier_promotion_v1"
GENESIS = "0" * 64

SPEC_KEYS = ("unpaired", "metric_mismatch", "miss_regression",
             "critical_fabrication", "beat_baseline_only", "audit_unknown")

VERDICT_SPLIT = ("rc", "vet_fail", "verdict", "fail_reasons",
                 "critical_fabrications", "n_audited", "lower_bounds",
                 "rule_of_three_upper", "audit_below_min")

PORTABILITY_LABELS = {
    "bundle": "MEASURED",
    "reference_split": "DERIVED",
    "candidate_record": "MEASURED",
    "parity": "DERIVED",
    "verdict": "DERIVED",
    "timing": "REPORTED",
    "machine": "MEASURED",
}


def _sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(obj):
    return gate.canonical_json_bytes(obj)


def _require_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be a dict")
    for key in spec:
        if key not in SPEC_KEYS:
            raise ValueError(f"unknown spec key: {key}")
    for key in SPEC_KEYS:
        if key in spec and not isinstance(spec[key], bool):
            raise ValueError(f"spec flag must be a bool: {key}")
    return {key: bool(spec.get(key, False)) for key in SPEC_KEYS}


def _inputs_sha256(rundir):
    """Normalized input digests keyed by run-relative path (host-local paths
    and Windows backslashes never enter the canonical bytes)."""
    digests = {}
    for root, _dirs, files in os.walk(rundir):
        for name in sorted(files):
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                key = os.path.relpath(path, rundir).replace("\\", "/")
                digests[key] = _sha256_hex(handle.read())
    return digests


def build_attempt_bundle(base_dir, name="bundle", spec=None):
    """Render the deterministic synthetic run directory and measure it."""
    spec = _require_spec(spec or {})
    rundir = gate.build_synth_rundir(base_dir, name, **spec)
    inputs = _inputs_sha256(rundir)
    bundle = {
        "name": name,
        "spec": spec,
        "inputs_sha256": inputs,
        "bundle_sha256": _sha256_hex(_canonical({"spec": spec, "inputs": inputs})),
    }
    return bundle, rundir


def _require_bundle(bundle):
    if not isinstance(bundle, dict):
        raise ValueError("bundle must be a dict")
    for key in ("name", "spec", "inputs_sha256", "bundle_sha256"):
        if key not in bundle:
            raise ValueError(f"bundle missing key: {key}")
    if not isinstance(bundle["name"], str) or not bundle["name"]:
        raise ValueError("bundle name must be a non-empty string")
    spec = _require_spec(bundle["spec"])
    inputs = bundle["inputs_sha256"]
    if (not isinstance(inputs, dict) or not inputs
            or not all(isinstance(k, str) and isinstance(v, str)
                       and len(v) == 64 for k, v in inputs.items())):
        raise ValueError("inputs_sha256 must be a non-empty dict of hex digests")
    expected = _sha256_hex(_canonical({"spec": spec, "inputs": inputs}))
    if bundle["bundle_sha256"] != expected:
        raise ValueError("bundle_sha256 does not match spec + inputs")


def _reference_split(rc, output, rundir):
    """Flatten the gate's captured verdict output into the parity split."""
    if output.startswith("VET_FAIL"):
        tokens = output.strip().split()
        code = tokens[1] if len(tokens) > 1 else ""
        record = {"rc": rc, "vet_fail": code}
        for key in VERDICT_SPLIT:
            if key not in record:
                record[key] = None
        return record
    receipt = json.loads(output)
    normalized = dict(receipt)
    normalized["inputs_sha256"] = {
        os.path.relpath(path, rundir).replace("\\", "/"): digest
        for path, digest in receipt["inputs_sha256"].items()
    }
    return {
        "rc": rc,
        "vet_fail": None,
        "verdict": receipt["verdict"],
        "fail_reasons": list(receipt["fail_reasons"]),
        "critical_fabrications": int(receipt["critical_fabrications"]),
        "n_audited": int(receipt["n_audited"]),
        "lower_bounds": {
            str(comp): float(bound)
            for comp, bound in receipt["bootstrap"]["lower_bounds"].items()
        },
        "rule_of_three_upper": float(receipt["rule_of_three_upper"]),
        "audit_below_min": receipt["audit_note"] is not None,
    }


def reference_replay(bundle, base_dir):
    """Recompute the reference verdict IN-PACKAGE by running the gate."""
    _require_bundle(bundle)
    rundir = gate.build_synth_rundir(base_dir, bundle["name"], **bundle["spec"])
    measured = _inputs_sha256(rundir)
    if measured != bundle["inputs_sha256"]:
        raise ValueError("replayed bundle inputs do not match the receipt bundle")
    rc, output = gate.run_verdict_capture(rundir)
    return _reference_split(rc, output, rundir)


def _validate_candidate_record(record):
    if not isinstance(record, dict):
        raise ValueError("candidate record must be a dict")
    if set(record) != set(VERDICT_SPLIT):
        raise ValueError("candidate record keys must be exactly the verdict split")
    if not isinstance(record["rc"], int) or isinstance(record["rc"], bool):
        raise ValueError("candidate rc must be an int")
    if record["vet_fail"] is not None and not isinstance(record["vet_fail"], str):
        raise ValueError("candidate vet_fail must be None or a string")
    if record["vet_fail"] is not None:
        # Engine contract: a vet-failed bundle renders NO receipt at all.
        if record["verdict"] is not None:
            raise ValueError("vet_fail record must carry no verdict")
        if record["rc"] == 0:
            raise ValueError("vet_fail record must not report rc 0")
        for key in ("fail_reasons", "critical_fabrications", "n_audited",
                    "lower_bounds", "rule_of_three_upper", "audit_below_min"):
            if record[key] is not None:
                raise ValueError(f"vet_fail record must leave {key} None")
        return
    if record["verdict"] not in ("PASS", "FAIL"):
        raise ValueError("candidate verdict must be PASS or FAIL when vet passed")
    if not isinstance(record["fail_reasons"], list) or not all(
            isinstance(r, str) for r in record["fail_reasons"]):
        raise ValueError("candidate fail_reasons must be a list of strings")
    for key in ("critical_fabrications", "n_audited"):
        if not isinstance(record[key], int) or isinstance(record[key], bool) or record[key] < 0:
            raise ValueError(f"candidate {key} must be a non-negative int")
    bounds = record["lower_bounds"]
    if (not isinstance(bounds, dict) or not bounds or not all(
            isinstance(k, str) and isinstance(v, float) for k, v in bounds.items())):
        raise ValueError("candidate lower_bounds must be a non-empty dict of floats")
    bound = record["rule_of_three_upper"]
    if not isinstance(bound, float) or not 0.0 <= bound <= 1.0:
        raise ValueError("candidate rule_of_three_upper must be a float in [0, 1]")
    if not isinstance(record["audit_below_min"], bool):
        raise ValueError("candidate audit_below_min must be a bool")
    if (record["verdict"] == "PASS") != (record["rc"] == 0):
        raise ValueError("candidate verdict must agree with rc (engine contract)")


def probe_engines():
    """MEASURE the gate's own deterministic controls on this host; never guess."""
    tmp = tempfile.mkdtemp(prefix="f55_probe_")
    controls = {}
    try:
        for fn in (gate.c1_clean_pass, gate.c2_unpaired, gate.c3_metric_mismatch,
                   gate.c4_missed_regression, gate.c5_critical_fabrication,
                   gate.c6_base_comparator, gate.c7_bootstrap_determinism,
                   gate.c8_receipt_hash_changes, gate.c9_rule_of_three,
                   gate.c10_audit_unknown):
            name, ok, _detail = fn(tmp)
            controls[name] = bool(ok)
        return {
            "schema": PORTABILITY_SCHEMA,
            "reference": REFERENCE_ENGINE,
            "controls": controls,
            "selftest_ok": all(controls.values()),
            "label": "MEASURED",
        }
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


def probe_machine():
    """MEASURE cpu and ram honestly; anything unmeasurable is UNAVAILABLE."""
    machine = {"cpu": os.cpu_count(), "ram": "UNAVAILABLE", "label": "MEASURED"}
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        machine["ram"] = int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        try:
            import resource

            machine["ram"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except Exception:
            machine["ram"] = "UNAVAILABLE"
    return machine


def _record_hash(receipt):
    body = {k: v for k, v in receipt.items() if k != "self_hash"}
    return _sha256_hex(_canonical(body))


class PortabilityChain:
    """Append-only chain of computed portability receipts (house idiom)."""

    def __init__(self, machine=None):
        self.chain = []
        self._machine = dict(machine) if machine is not None else probe_machine()

    def sign(self, bundle, candidate_record, candidate_engine, wall_ms=None):
        """Recompute the reference in-package and COMPUTE the parity verdict."""
        _require_bundle(bundle)
        if not isinstance(candidate_engine, str) or not candidate_engine:
            raise ValueError("candidate_engine must be a non-empty string")
        _validate_candidate_record(candidate_record)
        if wall_ms is not None and not isinstance(wall_ms, (int, float)):
            raise ValueError("wall_ms must be a number or None")
        tmp = tempfile.mkdtemp(prefix="f55_sign_")
        try:
            reference = reference_replay(bundle, tmp)
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
        parity = {key: (candidate_record[key] == reference[key])
                  for key in VERDICT_SPLIT}
        verdict = "PASS" if all(parity.values()) else "FAIL"
        prev = self.chain[-1]["self_hash"] if self.chain else GENESIS
        receipt = {
            "schema": PORTABILITY_SCHEMA,
            "bundle": {
                "name": bundle["name"],
                "spec": dict(bundle["spec"]),
                "inputs_sha256": dict(bundle["inputs_sha256"]),
                "bundle_sha256": bundle["bundle_sha256"],
            },
            "reference_engine": REFERENCE_ENGINE,
            "candidate_engine": candidate_engine,
            "reference_split": reference,
            "candidate_record": dict(candidate_record),
            "parity": parity,
            "verdict": verdict,
            "labels": dict(PORTABILITY_LABELS),
            "machine": dict(self._machine),
            "timing": {"wall_ms": wall_ms, "label": "REPORTED", "gates": False},
            "prev_hash": prev,
        }
        receipt["self_hash"] = _record_hash(receipt)
        self.chain.append(receipt)
        return receipt

    def verify(self):
        return verify_receipts(self.chain)


def verify_receipts(receipts):
    """Fail-closed, probe-free verification: recompute everything from records."""
    if not isinstance(receipts, list):
        return False
    prev = GENESIS
    for receipt in receipts:
        if not isinstance(receipt, dict):
            return False
        if receipt.get("schema") != PORTABILITY_SCHEMA:
            return False
        if receipt.get("prev_hash") != prev:
            return False
        if _record_hash(receipt) != receipt.get("self_hash"):
            return False
        bundle = receipt.get("bundle")
        try:
            _require_bundle(bundle)
            _validate_candidate_record(receipt.get("candidate_record"))
        except (ValueError, TypeError):
            return False
        if receipt.get("reference_engine") != REFERENCE_ENGINE:
            return False
        tmp = tempfile.mkdtemp(prefix="f55_verify_")
        try:
            reference = reference_replay(bundle, tmp)
        except ValueError:
            return False
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)
        if receipt.get("reference_split") != reference:
            return False
        parity = {key: (receipt["candidate_record"][key] == reference[key])
                  for key in VERDICT_SPLIT}
        verdict = "PASS" if all(parity.values()) else "FAIL"
        if receipt.get("parity") != parity or receipt.get("verdict") != verdict:
            return False
        if receipt.get("labels") != PORTABILITY_LABELS:
            return False
        prev = receipt["self_hash"]
    return True


def _no_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key refused: {key}")
        seen[key] = value
    return seen


def _refuse_non_finite(name):
    raise ValueError(f"non-finite JSON constant refused: {name}")


def strict_load_receipts(text):
    """Parse a receipt list, refusing duplicate keys, NaN and Infinity."""
    data = json.loads(text, object_pairs_hook=_no_duplicate_keys,
                      parse_constant=_refuse_non_finite)
    if not isinstance(data, list):
        raise ValueError("receipt file must be a JSON list of receipts")
    return data


def dump_receipts(chain):
    """Serialize a chain (or receipt list) to strict canonical JSON text."""
    receipts = chain.chain if isinstance(chain, PortabilityChain) else chain
    return json.dumps(receipts, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)
