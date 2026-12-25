from __future__ import annotations

import pytest
from conftest import frame, item, manifest


def body(hip=0.63, wrist=(0.51, 0.4), *, prone=False, seen=True, pose=True, crop=True, track="p"):
    joints = [[0.5, 0.4, 0] for _ in range(17)]
    joints[0] = [0.5, 0.39, 0.9]
    joints[9] = [*wrist, 0.9]
    for k in (5, 6):
        joints[k] = [0.40, 0.70, 0.9] if prone else [0.5, 0.45, 0.9]
    for k in (11, 12):
        joints[k] = [0.59, 0.70, 0.9] if prone else [0.5, hip, 0.9]
    attrs = {"pose": {"joints": 17}} if pose else {}
    if crop:
        attrs["tool"] = {"evaluated": True}
    return item(
        track=track,
        observed=seen,
        w=0.42 if prone else 0.2,
        h=0.18 if prone else 0.5,
        pose=joints if pose else [],
        attributes=attrs,
    )


def setup(home, scene, op, **kwargs):
    pose = manifest(home, "pose", "simcc", list(map(str, range(17))))
    scene["models"].append({"id": "pose", "artifact": pose, "mode": "person"})
    scene["nodes"].append({"op": op, "id": "movement", "deps": ["area"], "pose": "pose", **kwargs})
    scene["bindings"][0].update(root="movement", hits=1, hold_ms=0, recover_ms=0)
    return scene


@pytest.mark.parametrize("action,label", [("smoking", "cigarette"), ("phone", "cell_phone")])
def test_hand_object_stays_on_same_actor(home, scene, replay, action, label):
    spec = setup(home, scene, "gesture", action=action, model="tool", label=label)
    m = manifest(home, "tool", "fcos", [label])
    spec["models"].append({"id": "tool", "artifact": m, "mode": "person"})
    spec["bindings"][0].update(hits=2, hold_ms=200)

    def event(i, *objects):
        return frame(i * 200, *objects, evaluated=["base", "pose", "tool"])

    def tool(x=0.51, track="p"):
        return item(
            x, 0.41, track="", model="tool", w=0.02, h=0.02, label=label, attributes={"parent": track}
        )

    for f in [
        (body(), tool(track="other")),
        (body(), tool(0.56)),
        (body(crop=False), tool()),
        (body(track="other"), body(), tool()),
        (body(),),
    ]:
        assert not replay(spec, [event(i, *f) for i in range(3)])[0]
    frames = [
        event(0, body(), tool()),
        event(1, body(), tool()),
        event(2, body(crop=False)),
        event(3, body(crop=False)),
        event(4, body()),
        event(5, body()),
    ]
    ev, _ = replay(spec, frames)
    assert [(e["transition"], e["frame"]["pts_ms"]) for e in ev] == [("OPEN", 200), ("RECOVER", 1000)]
    assert ev[0]["body"]["hand"] == [0.51, 0.4]


def test_fall_needs_visible_transition(home, scene, replay):
    spec = setup(home, scene, "fall", require_transition=True)
    prone = body(prone=True)
    assert not replay(spec, [frame(0, prone), frame(200, prone)])[0]
    assert not replay(spec, [frame(0, body()), frame(200, body(pose=False)), frame(400, prone)])[0]
    ev, _ = replay(spec, [frame(0, body()), frame(200, prone), frame(400, prone)])
    assert len(ev) == 1 and ev[0]["body"]["posture"] == "fall_transition"
    spec["nodes"][-1]["require_transition"] = False
    ev, _ = replay(spec, [frame(0, prone)])
    assert ev[0]["body"]["posture"] == "lying"


def test_climb_has_a_finite_fence_and_visible_hands(home, scene, replay):
    spec = setup(home, scene, "climb", line=[[0.44, 0.54], [0.56, 0.54]])
    spec["bindings"][0].update(mode="pulse")

    def frames(x, final=0.43):
        return [frame(0, body(0.65)), frame(200, body(0.54, (x, 0.54))), frame(400, body(final))]

    assert len(replay(spec, frames(0.5))[0]) == 1
    assert not replay(spec, frames(0.83))[0]
    assert not replay(spec, frames(0.50, 0.63))[0]
