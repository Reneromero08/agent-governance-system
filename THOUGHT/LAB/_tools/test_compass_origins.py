import json
from hashlib import sha256
import struct

import pytest

from _tools import compass_origins as origins
from _tools.lab_inventory import LAB


def packet(coords, post):
    obj = dict(schema_family="CAT_CAS_HOLO_GEOMETRY", schema_version="1.4.0",
               evolution=dict(operator_id="test", path_history=[dict(post_digest=post)]),
               geometry=dict(coordinates=coords))
    return json.dumps(dict(obj, object_digest=origins.ident(obj))).encode()


def test_envelope_and_final_state_are_independent():
    data = {"x": 1}
    raw = packet(data, origins.ident(data))
    assert origins.state("a", raw)[0] == data
    with pytest.raises(ValueError, match="object digest"):
        origins.state("a", raw.replace(b'"x": 1', b'"x": 2'))
    with pytest.raises(ValueError, match="Final coordinate"):
        origins.state("a", packet(data, origins.ident({"x": 2})))


def test_trust_has_a_distinct_binary_encoding():
    data = [1.0] + [0.0] * 20
    post = sha256(struct.pack("<21d", *data)).hexdigest()
    raw = packet(data, post)
    assert origins.state("studies/memory/autonomous_trust/trust.holo", raw)[2] == post
    with pytest.raises(ValueError):
        origins.state("ordinary", raw)


def test_binds_episode_prefix_and_record_content():
    record = dict(prefix=origins.ident(dict(survey="a", trials=[])), claim=5)
    key = origins.ident(record)
    episode = dict(survey="a", trials=[dict(proof=key)])
    coords = [dict(observations=episode)]
    assert origins.trials(coords, {key: record}) == 1
    with pytest.raises(ValueError):
        origins.trials(coords, {key: dict(record, claim=6)})
    episode["trials"].insert(0, dict(proof=None))
    with pytest.raises(ValueError):
        origins.trials(coords, {key: record})


def test_control_needs_unique_final_arm_and_never_gets_binding_credit():
    fields = [("/geometry/coordinates/0/observations/trials/0/proof", "a")]
    saved = dict(histories=[dict(other="b"), dict(sham="a")])
    assert origins.bank([], "a", saved, None, fields)["bindings"] == 0
    with pytest.raises(ValueError):
        origins.bank([], "b", saved, None, fields)
    saved["histories"][-1]["learned"] = "a"
    with pytest.raises(ValueError):
        origins.bank([], "a", saved, None, fields)


def test_recourse_does_not_treat_array_digests_as_input_files():
    name = "knowability_reports/recourse_discovery.holo"
    data, *_ = origins.state(name, (LAB / origins.BASE / name).read_bytes())
    fields = list(origins.compass._digest_fields(data))
    assert origins.recourse(data, fields)["state_fields"] == 2643
    data["certificate"]["source"] += " "
    with pytest.raises(ValueError):
        origins.recourse(data, fields)
