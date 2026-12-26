"""Exercise the Python buffer boundary on manufactured data."""

import numpy as np
import pytest

import felix


def _speckle(x, y):
    return (
        128
        + 40 * np.sin(0.27 * x + 0.11 * y) * np.cos(0.19 * y - 0.07 * x)
        + (25 * np.sin(0.53 * x - 0.41 * y))
    )


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "float32", "float64"])
def test_in_memory_subpixel_translation(dtype):
    y, x = np.mgrid[:80, :80]
    shift_u, shift_v = 1.4, -0.7
    images = np.stack((_speckle(x, y), _speckle(x - shift_u, y - shift_v))).astype(
        dtype
    )
    images.setflags(write=False)
    roi = np.zeros((80, 80), dtype=bool)
    roi[20:60, 20:60] = True
    result = felix.correlate2d(
        images,
        roi,
        {
            "subset_size": 19,
            "subset_step": 8,
            "max_disp": 5,
            "num_threads": 1,
            "seed_strategy": "fft_single_win",
            "seeds": [{"x": 40, "y": 40}],
            "image_filter_kernel": 1,
        },
    )
    assert result.u.shape == (1, result.num_ss)
    assert result.ss_x.shape == (result.num_ss,)
    assert result.num_ss > 0
    assert not result.stereo
    assert result.u_mm is None
    assert np.isfinite(result.u).all()
    np.testing.assert_allclose(result.u, shift_u, atol=0.06, rtol=0)
    np.testing.assert_allclose(result.v, shift_v, atol=0.06, rtol=0)
    strain = felix.calculate_strain(result, {"window_size": 3, "num_threads": 1})
    assert strain.num_frames == 1
    assert strain.valid_window.any()


def test_strain_from_arrays_matches_uniform_stretch():
    y, x = np.mgrid[:7, :7]
    ux, vy = 0.02, 0.03
    result = felix.calculate_strain_from_arrays(
        x.ravel(),
        y.ravel(),
        ux * x.reshape(1, -1),
        vy * y.reshape(1, -1),
        x.shape,
        {"window_size": 3, "num_threads": 1},
    )
    valid = result.valid_window.astype(bool)
    assert valid.any()
    np.testing.assert_allclose(
        result.principal_strain[valid],
        np.broadcast_to(
            [vy + vy**2 / 2, ux + ux**2 / 2], result.principal_strain[valid].shape
        ),
        atol=1e-12,
        rtol=0,
    )


def test_invalid_shapes_and_configuration():
    images = np.zeros((2, 32, 32))
    roi = np.ones((32, 32), dtype=bool)
    with pytest.raises(ValueError, match="ROI"):
        felix.correlate2d(images, roi.T[:30])
    with pytest.raises(ValueError, match="InvalidSubsetSize"):
        felix.correlate2d(images, roi, {"subset_size": 0})
    with pytest.raises(ValueError, match="UnknownField"):
        felix.correlate2d(images, roi, {"subset_sze": 19})
    with pytest.raises(ValueError, match="same shape"):
        felix.correlate3d(images, images[:, :10], roi, {})
    with pytest.raises(ValueError, match="displacement shapes"):
        felix.calculate_strain_from_arrays([0], [0], [[0.0]], [[0.0, 1.0]], (1, 1))


def test_in_memory_stereo_recovers_depth_and_translation():
    y, x = np.mgrid[:80, :80]
    left = np.stack((_speckle(x, y), _speckle(x - 1.4, y + 0.7)))
    right = np.stack((_speckle(x + 4, y), _speckle(x + 4 - 1.4, y + 0.7))).astype(
        np.float32
    )
    roi = np.zeros_like(x, dtype=bool)
    roi[20:60, 20:60] = True
    camera = {"fx": 100, "fy": 100, "cx": 40, "cy": 40}
    calibration = {"cam0": camera, "cam1": camera, "translation": [-2, 0, 0]}
    result = felix.correlate3d(
        left,
        right,
        roi,
        calibration,
        {
            "subset_size": 19,
            "subset_step": 8,
            "max_disp": 8,
            "num_threads": 1,
            "seed_strategy": "fft_single_win",
            "seeds": [{"x": 40, "y": 40}],
            "image_filter_kernel": 1,
        },
    )
    assert result.stereo
    assert result.num_frames == 2  # Stereo includes the reference reconstruction.
    assert result.num_ss > 0
    np.testing.assert_allclose(result.z_mm, 50, atol=1e-4, rtol=0)
    np.testing.assert_allclose(result.u_mm[1], 0.7, atol=1e-4, rtol=0)
    np.testing.assert_allclose(result.v_mm[1], -0.35, atol=1e-4, rtol=0)
    np.testing.assert_allclose(result.w_mm[1], 0, atol=1e-4, rtol=0)
