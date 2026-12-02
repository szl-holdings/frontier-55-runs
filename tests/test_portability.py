"""FA4/TK portability receipt contract tests for the promotion gate engine.

Verdicts derive from measured gate replays; forged verdicts fail closed;
timing never gates; probes stay honest; no receipt authorizes promotion.
"""
import copy
import inspect
import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "kit", "promotion"))

import gate_promotion as gate  # noqa: E402
from portability import (  # noqa: E402
    GENESIS,
    PORTABILITY_LABELS,
    PORTABILITY_SCHEMA,
    SPEC_KEYS,
    VERDICT_SPLIT,
    PortabilityChain,
    build_attempt_bundle,
    dump_receipts,
    probe_engines,
    probe_machine,
    reference_replay,
    strict_load_receipts,
    verify_receipts,
)
from portability import _record_hash  # noqa: E402

MACHINE = {"cpu": 1, "ram": "UNAVAILABLE", "label": "MEASURED"}


def make_bundle(spec=None, name="bundle"):
    tmp = tempfile.mkdtemp(prefix="f55_test_bundle_")
    bundle, _rundir = build_attempt_bundle(tmp, name=name, spec=spec)
    return tmp, bundle


def make_chain():
    return PortabilityChain(machine=MACHINE)


def sign_reference_replay(chain, bundle):
    tmp = tempfile.mkdtemp(prefix="f55_test_sign_")
    reference = reference_replay(bundle, tmp)
    return chain.sign(bundle, reference, "gate-replay")


def test_labels_cover_every_labeled_receipt_field():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = sign_reference_replay(chain, bundle)
    assert set(PORTABILITY_LABELS) <= set(receipt)
    assert receipt["labels"] == PORTABILITY_LABELS


def test_probe_engines_measures_all_ten_controls():
    probed = probe_engines()
    assert probed["label"] == "MEASURED"
    assert probed["schema"] == PORTABILITY_SCHEMA
    assert probed["reference"] == "frontier_promotion_v1"
    assert len(probed["controls"]) == 10
    assert probed["selftest_ok"] is True
    assert all(probed["controls"].values())


def test_probe_engines_deterministic():
    assert probe_engines()["controls"] == probe_engines()["controls"]


def test_probe_machine_honest():
    machine = probe_machine()
    assert machine["label"] == "MEASURED"
    assert isinstance(machine["cpu"], int) and machine["cpu"] >= 1
    assert machine["ram"] == "UNAVAILABLE" or isinstance(machine["ram"], (int, float))


def test_bundle_deterministic_and_measured():
    tmp1, bundle1 = make_bundle({"critical_fabrication": True})
    tmp2, bundle2 = make_bundle({"critical_fabrication": True})
    assert bundle1["bundle_sha256"] == bundle2["bundle_sha256"]
    assert bundle1["inputs_sha256"] == bundle2["inputs_sha256"]
    assert len(bundle1["inputs_sha256"]) == 7  # candidates, metrics, peritem, audit, regression, 2 baselines


def test_bundle_renders_engine_loadable_rundir():
    tmp = tempfile.mkdtemp(prefix="f55_test_loadable_")
    bundle, rundir = build_attempt_bundle(tmp)
    data = gate.load_rundir(rundir)  # raises GateError if the bundle is unloadable
    assert len(data["cand_scores"]) == 40
    rc, output = gate.run_verdict_capture(rundir)
    assert rc == 0
    assert '"PASS"' in output


def test_reference_replay_clean_spec_passes():
    tmp, bundle = make_bundle()
    reference = reference_replay(bundle, tmp)
    assert reference["rc"] == 0
    assert reference["vet_fail"] is None
    assert reference["verdict"] == "PASS"
    assert reference["fail_reasons"] == []


def test_reference_replay_critical_fabrication_fails():
    tmp, bundle = make_bundle({"critical_fabrication": True})
    reference = reference_replay(bundle, tmp)
    assert reference["verdict"] == "FAIL"
    assert any("CRITICAL_FABRICATION" in r for r in reference["fail_reasons"])


def test_reference_replay_missed_regression_fails():
    tmp, bundle = make_bundle({"miss_regression": True})
    reference = reference_replay(bundle, tmp)
    assert reference["verdict"] == "FAIL"
    assert any("REGRESSION" in r for r in reference["fail_reasons"])


def test_reference_replay_beat_baseline_only_fails():
    tmp, bundle = make_bundle({"beat_baseline_only": True})
    reference = reference_replay(bundle, tmp)
    assert reference["verdict"] == "FAIL"
    assert any("BASE_COMPARATOR" in r for r in reference["fail_reasons"])


def test_reference_replay_metric_mismatch_vet_fails():
    tmp, bundle = make_bundle({"metric_mismatch": True})
    reference = reference_replay(bundle, tmp)
    assert reference["rc"] == 1
    assert reference["vet_fail"] == "METRIC_MISMATCH"
    assert reference["verdict"] is None


def test_reference_replay_unpaired_vet_fails():
    tmp, bundle = make_bundle({"unpaired": True})
    reference = reference_replay(bundle, tmp)
    assert reference["vet_fail"] == "PAIRING"


def test_reference_replay_audit_unknown_vet_fails():
    tmp, bundle = make_bundle({"audit_unknown": True})
    reference = reference_replay(bundle, tmp)
    assert reference["vet_fail"] == "AUDIT_UNKNOWN_ITEM"


def test_reference_replay_deterministic():
    tmp, bundle = make_bundle()
    assert reference_replay(bundle, tmp) == reference_replay(bundle, tmp)


def test_sign_computes_pass_on_reference_replay():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = sign_reference_replay(chain, bundle)
    assert receipt["verdict"] == "PASS"
    assert all(receipt["parity"].values())
    assert set(receipt["parity"]) == set(VERDICT_SPLIT)


def test_sign_computes_honest_fail_on_tampered_candidate():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f55_tamper_")
    reference = dict(reference_replay(bundle, tmp))
    reference["fail_reasons"] = reference["fail_reasons"] + ["FORGED_EXTRA"]
    receipt = chain.sign(bundle, reference, "gate-replay")
    assert receipt["verdict"] == "FAIL"
    assert receipt["parity"]["fail_reasons"] is False


def test_candidate_claiming_pass_on_vet_fail_bundle_fails_parity():
    chain = make_chain()
    _tmp, bundle = make_bundle({"metric_mismatch": True})
    liar = {
        "rc": 0,
        "vet_fail": None,
        "verdict": "PASS",
        "fail_reasons": [],
        "critical_fabrications": 0,
        "n_audited": 5,
        "lower_bounds": {"frozen_0_8b": 0.1, "unadapted_base": 0.1},
        "rule_of_three_upper": 0.0148,
        "audit_below_min": True,
    }
    receipt = chain.sign(bundle, liar, "candidate-gate")
    assert receipt["verdict"] == "FAIL"
    assert receipt["parity"]["vet_fail"] is False


def test_honest_vet_fail_replay_passes_parity():
    chain = make_chain()
    _tmp, bundle = make_bundle({"metric_mismatch": True})
    tmp = tempfile.mkdtemp(prefix="f55_honest_")
    reference = reference_replay(bundle, tmp)
    receipt = chain.sign(bundle, reference, "gate-replay")
    assert receipt["verdict"] == "PASS"
    assert chain.verify() is True


def test_sign_has_no_verdict_parameter():
    assert "verdict" not in inspect.signature(PortabilityChain.sign).parameters


def test_sign_refuses_unknown_spec_key():
    with pytest.raises(ValueError):
        make_bundle({"not_a_flag": True})


def test_sign_refuses_non_bool_spec_value():
    with pytest.raises(ValueError):
        make_bundle({"unpaired": "yes"})


def test_sign_refuses_tampered_bundle_sha():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    bundle["bundle_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        chain.sign(bundle, {}, "gate-replay")


def test_reference_replay_refuses_tampered_inputs():
    _tmp, bundle = make_bundle()
    bundle["inputs_sha256"]["peritem.jsonl"] = "0" * 64
    tmp = tempfile.mkdtemp(prefix="f55_inputs_")
    with pytest.raises(ValueError):
        reference_replay(bundle, tmp)


def test_candidate_record_refuses_missing_key():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f55_miss_")
    reference = reference_replay(bundle, tmp)
    del reference["verdict"]
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay")


def test_candidate_record_refuses_extra_key():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f95_extra_")
    reference = reference_replay(bundle, tmp)
    reference["bonus"] = 1
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay")


def test_candidate_record_refuses_wrong_type():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f55_wrong_")
    reference = reference_replay(bundle, tmp)
    reference["critical_fabrications"] = "zero"
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay")


def test_candidate_record_refuses_verdict_rc_disagreement():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f55_dis_")
    reference = reference_replay(bundle, tmp)
    reference["rc"] = 1  # verdict stays PASS
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay")


def test_candidate_record_refuses_empty_lower_bounds():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f55_lb_")
    reference = reference_replay(bundle, tmp)
    reference["lower_bounds"] = {}
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay")


def test_candidate_record_refuses_non_bool_audit_flag():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f55_abm_")
    reference = reference_replay(bundle, tmp)
    reference["audit_below_min"] = "yes"
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay")


def test_sign_refuses_empty_candidate_engine_label():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f95_eng_")
    reference = reference_replay(bundle, tmp)
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "")


def test_sign_refuses_non_string_wall_ms():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    tmp = tempfile.mkdtemp(prefix="f95_wm_")
    reference = reference_replay(bundle, tmp)
    with pytest.raises(ValueError):
        chain.sign(bundle, reference, "gate-replay", wall_ms="fast")


def test_chain_genesis_and_continuity():
    chain = make_chain()
    _tmp1, bundle1 = make_bundle(name="b1")
    first = sign_reference_replay(chain, bundle1)
    assert first["prev_hash"] == GENESIS == "0" * 64
    _tmp2, bundle2 = make_bundle({"critical_fabrication": True}, name="b2")
    second = sign_reference_replay(chain, bundle2)
    assert second["prev_hash"] == first["self_hash"]


def test_self_hash_recomputes():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = sign_reference_replay(chain, bundle)
    assert _record_hash(receipt) == receipt["self_hash"]


def test_verify_passes_untampered_mixed_chain():
    chain = make_chain()
    _tmp1, bundle1 = make_bundle()
    sign_reference_replay(chain, bundle1)
    _tmp2, bundle2 = make_bundle({"miss_regression": True})
    tmp = tempfile.mkdtemp(prefix="f55_mix_")
    reference = reference_replay(bundle2, tmp)
    chain.sign(bundle2, reference, "gate-replay", wall_ms=7.5)
    assert chain.verify() is True
    assert verify_receipts(chain.chain) is True


def test_verify_fails_on_tampered_candidate_record():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = dict(sign_reference_replay(chain, bundle))
    receipt["candidate_record"]["n_audited"] = 999
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_forged_verdict_even_with_recomputed_hash():
    chain = make_chain()
    _tmp, bundle = make_bundle({"critical_fabrication": True})
    tmp = tempfile.mkdtemp(prefix="f95_forged_")
    reference = reference_replay(bundle, tmp)
    tampered = dict(reference)
    tampered["fail_reasons"] = list(reference["fail_reasons"]) + ["LIE"]
    receipt = dict(chain.sign(bundle, tampered, "candidate-gate"))
    assert receipt["verdict"] == "FAIL"
    forged = copy.deepcopy(receipt)
    forged["verdict"] = "PASS"
    forged["parity"] = {k: True for k in VERDICT_SPLIT}
    forged["self_hash"] = _record_hash(forged)
    assert verify_receipts([forged]) is False


def test_verify_fails_on_broken_prev_hash():
    chain = make_chain()
    _tmp1, bundle1 = make_bundle()
    first = sign_reference_replay(chain, bundle1)
    _tmp2, bundle2 = make_bundle()
    second = sign_reference_replay(chain, bundle2)
    tampered = copy.deepcopy(second)
    tampered["prev_hash"] = "f" * 64
    assert verify_receipts([first, tampered]) is False


def test_verify_fails_on_reorder():
    chain = make_chain()
    _tmp1, bundle1 = make_bundle()
    first = sign_reference_replay(chain, bundle1)
    _tmp2, bundle2 = make_bundle()
    second = sign_reference_replay(chain, bundle2)
    assert verify_receipts([second, first]) is False


def test_verify_fails_on_wrong_schema():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = dict(sign_reference_replay(chain, bundle))
    receipt["schema"] = "szl.forged/v9"
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_tampered_reference_split():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = copy.deepcopy(sign_reference_replay(chain, bundle))
    receipt["reference_split"]["lower_bounds"]["frozen_0_8b"] = 0.123456
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_tampered_spec():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = copy.deepcopy(sign_reference_replay(chain, bundle))
    receipt["bundle"]["spec"]["critical_fabrication"] = True
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is False


def test_verify_fails_on_tampered_labels():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = copy.deepcopy(sign_reference_replay(chain, bundle))
    receipt["labels"]["verdict"] = "MEASURED"
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is False


def test_verify_ignores_timing_never_gates():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = copy.deepcopy(sign_reference_replay(chain, bundle))
    receipt["timing"]["wall_ms"] = 10 ** 12
    receipt["self_hash"] = _record_hash(receipt)
    assert verify_receipts([receipt]) is True


def test_verify_fails_on_non_list_input():
    assert verify_receipts({"schema": PORTABILITY_SCHEMA}) is False
    assert verify_receipts("not-a-chain") is False


def test_wall_ms_none_stays_unavailable_not_invented():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = sign_reference_replay(chain, bundle)
    assert receipt["timing"]["wall_ms"] is None
    assert receipt["timing"]["label"] == "REPORTED"
    assert receipt["timing"]["gates"] is False


def test_machine_recorded_verbatim():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = sign_reference_replay(chain, bundle)
    assert receipt["machine"] == MACHINE


def test_honest_fail_receipt_is_valid_evidence():
    chain = make_chain()
    _tmp, bundle = make_bundle({"beat_baseline_only": True})
    tmp = tempfile.mkdtemp(prefix="f95_evid_")
    reference = reference_replay(bundle, tmp)
    assert reference["verdict"] == "FAIL"  # the GATE verdict is an honest FAIL
    receipt = chain.sign(bundle, reference, "gate-replay", wall_ms=2.5)
    # the PARITY verdict is PASS: the candidate reproduced the gate's honest FAIL
    assert receipt["verdict"] == "PASS"
    assert receipt["reference_split"]["verdict"] == "FAIL"
    assert chain.verify() is True


def test_roundtrip_dump_strict_load_verify():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    sign_reference_replay(chain, bundle)
    text = dump_receipts(chain)
    loaded = strict_load_receipts(text)
    assert loaded == chain.chain
    assert verify_receipts(loaded) is True


def test_strict_load_refuses_duplicate_keys():
    with pytest.raises(ValueError):
        strict_load_receipts('[{"rc": 0, "rc": 1}]')


def test_strict_load_refuses_nan():
    with pytest.raises(ValueError):
        strict_load_receipts('[{"wall_ms": NaN}]')


def test_strict_load_refuses_infinity():
    with pytest.raises(ValueError):
        strict_load_receipts('[{"wall_ms": Infinity}]')


def test_strict_load_refuses_non_list():
    with pytest.raises(ValueError):
        strict_load_receipts('{"schema": "szl.f55.portability/v1"}')


def test_dump_is_canonical_json():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    sign_reference_replay(chain, bundle)
    text = dump_receipts(chain)
    parsed = json.loads(text)
    assert parsed == chain.chain
    assert text == json.dumps(chain.chain, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False)


def test_receipt_proves_parity_not_promotion():
    chain = make_chain()
    _tmp, bundle = make_bundle()
    receipt = sign_reference_replay(chain, bundle)
    assert receipt["reference_engine"] == "frontier_promotion_v1"
    assert "promotion" not in receipt or receipt.get("verdict") in ("PASS", "FAIL")
