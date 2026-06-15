import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.setup import TrueParamsSpec, gen_mesh, nominal_correlation_range
from examples.simulation_study.param_specs import (
    DataSpec,
    SimulationStudySpec,
    mesh_kwargs,
)


def test_extended_mesh_keeps_original_domain_and_expands_bbox():
    mesh = gen_mesh(
        11,
        domain_x=(0.0, 10.0),
        domain_y=(0.0, 10.0),
        extension_distance=5.0,
        outer_mesh_factor=2.0,
    )

    assert mesh.bbox.xmin == -5.0
    assert mesh.bbox.xmax == 15.0
    assert mesh.bbox.ymin == -5.0
    assert mesh.bbox.ymax == 15.0
    assert np.allclose(
        mesh.loc_domain,
        np.asarray([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]),
    )
    assert mesh.n > 11 * 11
    assert mesh.n < 21 * 21


def test_mesh_kwargs_uses_two_correlation_ranges_by_default():
    true = TrueParamsSpec(
        nu=0.5,
        n_freqs=0,
        theta_logkappa=[np.log(0.5)],
        theta_logsigma=[0.0],
        theta_vx=[0.0],
        theta_vy=[0.0],
    )
    spec = SimulationStudySpec(true=true, data=DataSpec(extension_factor=2.0))

    assert np.isclose(nominal_correlation_range(true), 4.0)
    assert np.isclose(mesh_kwargs(spec)["extension_distance"], 8.0)


def test_mesh_kwargs_allows_fixed_extension_distance_override():
    spec = SimulationStudySpec(data=DataSpec(extension_distance=1.25))

    assert mesh_kwargs(spec)["extension_distance"] == 1.25
