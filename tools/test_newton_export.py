# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for tools/newton_export.py gravity serialization (issue #29)."""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import newton_export


class _FakeArray:
    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float32)

    def numpy(self):
        return self._data


@pytest.mark.parametrize(
    "gravity,expected",
    [
        ([[0.0, -9.81, 0.0]], [0.0, -9.81, 0.0]),
        ([[0.0, 0.0, 0.0]], [0.0, 0.0, 0.0]),
        ([[0.0, 0.0, -9.81]], [0.0, 0.0, -9.81]),
        ([0.0, -9.81, 0.0], [0.0, -9.81, 0.0]),
        ([[0.0, -9.81, 0.0], [0.0, -9.81, 0.0]], [0.0, -9.81, 0.0]),
    ],
)
def test_model_gravity_preserves_authored_vector(gravity, expected):
    model = SimpleNamespace(gravity=_FakeArray(gravity))
    assert newton_export._model_gravity(model) == pytest.approx(expected, abs=1e-6)


def test_model_gravity_rejects_differing_per_world_gravity():
    model = SimpleNamespace(gravity=_FakeArray([[0.0, 0.0, -9.81], [0.0, -9.81, 0.0]]))
    with pytest.raises(ValueError, match="single gravity vector"):
        newton_export._model_gravity(model)


def test_export_model_gravity_end_to_end():
    newton = pytest.importorskip("newton")
    wp = pytest.importorskip("warp")

    cases = [
        ("y_up", newton.Axis.Y, (0.0, -9.81, 0.0)),
        ("zero_g", newton.Axis.Y, (0.0, 0.0, 0.0)),
        ("z_up", newton.Axis.Z, (0.0, 0.0, -9.81)),
    ]
    for name, up_axis, grav in cases:
        b = newton.ModelBuilder(up_axis=up_axis, gravity=grav)
        body = b.add_body(xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()))
        b.add_shape_sphere(body=body, radius=0.1)
        b.add_ground_plane()
        m = b.finalize(device="cpu")
        with tempfile.TemporaryDirectory() as out:
            newton_export.export_model(m, out, name=name)
            s = json.loads((Path(out) / "scene.json").read_text())
            assert s["gravity"] == pytest.approx(list(grav), abs=1e-5)
