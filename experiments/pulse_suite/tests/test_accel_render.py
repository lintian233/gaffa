from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from accel_render import background, check_file, render_one, run
from accel_response import harmonics, phase_law, profile_harmonics


def case(model, knee=1.):
    n, dt = 64_031, .015
    s = dict(model=model, period=1.251, duty=.03, phase=.213, second_height=.3,
             second_phase=.2, a=215., j=-.133, s=.00018, pb_s=7200., x_lts=1.,
             theta_rad=2.32, tau_fraction=.025, dm_true=753.5, dm_trial=754., knee_hz=knee)
    return dict(id="test", nsamples=n, tsamp=dt, duration=n*dt, source=s if model else None,
                knee_hz=knee, mean_flux=.017, white_seed=3137, red_seed=5334)


@pytest.mark.parametrize("n", [2048, 2049])
def test_red_noise_psd_including_last_frequency_and_dc(n):
    dt, knee = .01, 2.
    white = background(n, dt, 0., 42, 100)
    assert np.array_equal(white, background(n, dt, 0., 42, 101))
    assert abs(white.mean(dtype=np.float64)) < 1e-7
    k = np.r_[np.arange(1, 49), n//2]
    power = []
    for seed in range(192):
        red = background(n, dt, knee, 42, seed)-white
        assert abs(red.mean(dtype=np.float64)) < 1e-7
        spectrum = np.fft.rfft(red.astype(np.float64))
        power.append(np.abs(spectrum[k])**2 / (n*(knee*n*dt/k)**2))
    # Also test the real-only Nyquist variance for even N, separately from
    # interior complex modes. Each coloured draw has an independent seed.
    power = np.array(power)
    assert power[:, :-1].mean() == pytest.approx(1, abs=.04)
    assert power[:, -1].mean() == pytest.approx(1, abs=.28)


def test_noise_weights_do_not_change_injected_pulse():
    c = case("jerk")
    f, _ = phase_law(c["source"], c["duration"])
    _, raw = profile_harmonics(c["source"], f, c["tsamp"])
    _, white = profile_harmonics(dict(c["source"], knee_hz=0.), f, c["tsamp"])
    _, weighted = harmonics(c["source"], f, c["tsamp"])
    np.testing.assert_array_equal(raw, white)
    assert abs(weighted[0]) < abs(raw[0])
    assert np.linalg.norm(weighted) < np.linalg.norm(raw)


@pytest.mark.parametrize("model", ["snap", "orbit", None])
def test_real_file_including_pairwise_noise_subtraction(tmp_path, model):
    c = case(model)
    if model is None:
        c.pop("mean_flux")
    row = render_one((tmp_path,c))
    actual = np.fromfile(tmp_path/"test.f32", dtype="<f4")
    bg = background(c["nsamples"], c["tsamp"], 1., c["white_seed"], c["red_seed"])
    assert actual.size == c["nsamples"]
    assert row["probe_max_abs_error"] < 1e-6
    if model is None:
        np.testing.assert_array_equal(actual, bg)
        assert row["raw_signal_l2"] == 0
    else:
        assert np.linalg.norm(actual.astype(float)-bg) == pytest.approx(row["raw_signal_l2"], rel=1e-6)
    with pytest.raises(FileExistsError):
        render_one((tmp_path,c))


def test_corruption_and_wrong_manifest_are_detected(tmp_path):
    c = case(None, 0.)
    result = render_one((tmp_path,c))
    path = tmp_path/"test.f32"
    indices = np.array([0])
    args = (c, result["sha256"], indices, np.array([0.]), np.empty(0))
    x = np.memmap(path, mode="r+", dtype="<f4")
    x[0] = 12.
    x.flush()
    with pytest.raises(ValueError, match="SHA-256"):
        check_file(path, *args)
    x[0] = np.nan
    x.flush()
    with pytest.raises(ValueError, match="nonfinite"):
        check_file(path, *args)
    (tmp_path/"manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        run(tmp_path, "wrong hash", 1)
