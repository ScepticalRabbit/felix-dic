"""NumPy interface to the native Felix engine."""

import json
from os import fsdecode

import numpy as np

from ..cython import _native

_PIXEL_KINDS = {
    np.dtype(dtype): index
    for index, dtype in enumerate(
        ("uint8", "uint16", "uint32", "float32", "float64"), 1
    )
}


class DicResults:
    """Correlation results with pixel coordinates and frame-by-subset NumPy arrays.

    Stereo runs also include disparity and world coordinates and displacements in mm.
    """

    def __init__(self, owner, values):
        self._owner = owner
        self.num_frames, self.num_ss, self.num_ss_x, self.num_ss_y, arrays = values
        for name, array in arrays.items():
            if array is not None:
                array.setflags(write=False)
                if name not in {"ss_x", "ss_y"}:
                    array = array.reshape(self.num_frames, self.num_ss)
            setattr(self, name, array)
        self.stereo = self.z_mm is not None


class StrainResults:
    """Strain results with axes for frame and window, followed by component if present."""

    def __init__(self, values):
        self.num_frames, self.nwindows, self.nss_x, self.nss_y, arrays = values
        components = {"def_grad": (6,), "strain": (4,), "principal_strain": (2,)}
        for name, array in arrays.items():
            shape = (self.num_frames, self.nwindows, *components.get(name, ()))
            setattr(self, name, array.reshape(shape))


def _request(config, **fields):
    return json.dumps(
        {"config": {} if config is None else config, **fields}, allow_nan=False
    ).encode("utf-8")


def _paths(paths):
    if isinstance(paths, (str, bytes)):
        raise TypeError("Expected a sequence of image paths")
    filenames = [fsdecode(path) for path in paths]
    if len(filenames) < 2:
        raise ValueError("Provide a reference image and at least one deformed image")
    if any("\0" in path for path in filenames):
        raise ValueError("Image paths cannot contain NUL")
    return filenames


def _roi(roi, shape=None):
    mask = np.asarray(roi)
    if mask.ndim != 2 or not mask.size or (shape is not None and mask.shape != shape):
        raise ValueError("Expected a nonempty ROI with shape (height, width)")
    return np.require(mask != 0, dtype=np.uint8, requirements=("C", "A"))


def _images(images):
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[0] < 2 or not images.size:
        raise ValueError(
            "Expected images with shape (frames, height, width) and at least two frames"
        )
    dtype = images.dtype.newbyteorder("=")
    if dtype not in _PIXEL_KINDS:
        raise TypeError("Expected uint8, uint16, uint32, float32 or float64 images")
    return np.require(images, dtype=dtype, requirements=("C", "A"))


def _calibration(calibration):
    if isinstance(calibration, dict):
        return {"calibration": calibration}
    path = fsdecode(calibration)
    if "\0" in path:
        raise ValueError("Calibration path cannot contain NUL")
    return {"calib_path": path}


def correlate2d(images, roi, config=None):
    """Correlate a stack of images using a matching ROI and optional Zig config overrides."""
    images = _images(images)
    frames, height, width = images.shape
    request = _request(
        config,
        frames=frames,
        height=height,
        width=width,
        pixel_kind=_PIXEL_KINDS[images.dtype],
    )
    return DicResults(*_native.correlate(request, _roi(roi, (height, width)), images))


def correlate2d_files(paths, roi, config=None):
    """Correlate an ordered sequence of TIFF paths, starting with the reference image."""
    request = _request(config, paths=_paths(paths))
    return DicResults(*_native.correlate(request, _roi(roi)))


def correlate3d(left, right, roi, calibration, config=None):
    """Correlate synchronized stereo image stacks with a calibration file or mapping."""
    left, right = _images(left), _images(right)
    if left.shape != right.shape:
        raise ValueError("Stereo image stacks must have the same shape")
    frames, height, width = left.shape
    request = _request(
        config,
        frames=frames,
        height=height,
        width=width,
        pixel_kind=_PIXEL_KINDS[left.dtype],
        right_pixel_kind=_PIXEL_KINDS[right.dtype],
        **_calibration(calibration),
    )
    return DicResults(
        *_native.correlate(request, _roi(roi, (height, width)), left, right)
    )


def correlate3d_files(left, right, roi, calibration, config=None):
    """Correlate synchronized TIFF sequences using a calibration file or mapping."""
    left, right = _paths(left), _paths(right)
    if len(left) != len(right):
        raise ValueError("Stereo image sequences must have the same length")
    request = _request(
        config, paths=left, right_paths=right, **_calibration(calibration)
    )
    return DicResults(*_native.correlate(request, _roi(roi)))


def calculate_strain(dic, config=None, *, filenames=()):
    """Calculate planar or surface strain from correlation results."""
    if not isinstance(dic, DicResults):
        raise TypeError("Expected DicResults")
    request = _request(config, filenames=[fsdecode(path) for path in filenames])
    return StrainResults(_native.strain(request, dic._owner))


def calculate_strain_from_arrays(
    ss_x,
    ss_y,
    u,
    v,
    grid_shape,
    config=None,
    *,
    compact=False,
    x_mm=None,
    y_mm=None,
    z_mm=None,
    w=None,
    filenames=(),
):
    """Fit strain to displacement arrays with shape (frames, points).

    Grid shape is (rows, columns). Compact input supplies only sampled points.
    Supply physical coordinates and w together for surface strain.
    """
    nss_y, nss_x = grid_shape
    if any(
        not isinstance(size, (int, np.integer)) or size <= 0 for size in (nss_y, nss_x)
    ):
        raise ValueError("Expected two positive grid dimensions")
    x = np.require(ss_x, dtype=np.int32, requirements=("C", "A"))
    y = np.require(ss_y, dtype=np.int32, requirements=("C", "A"))
    u = np.require(u, dtype=np.float64, requirements=("C", "A"))
    v = np.require(v, dtype=np.float64, requirements=("C", "A"))
    stride = x.size if compact else nss_x * nss_y
    if (
        x.ndim != 1
        or x.shape != y.shape
        or x.size != stride
        or u.ndim != 2
        or u.shape != v.shape
        or u.shape[1] != stride
        or not u.size
    ):
        raise ValueError("Grid coordinates and displacement shapes do not match")
    spatial = any(value is not None for value in (x_mm, y_mm, z_mm, w))
    physical = (None,) * 4
    if spatial:
        if any(
            value is None or np.shape(value) != u.shape
            for value in (x_mm, y_mm, z_mm, w)
        ):
            raise ValueError(
                "Each physical coordinate and w must match the displacement shape"
            )
        physical = tuple(
            np.require(value, dtype=np.float64, requirements=("C", "A"))
            for value in (x_mm, y_mm, z_mm, w)
        )
    request = _request(
        config,
        nss_x=int(nss_x),
        nss_y=int(nss_y),
        frames=u.shape[0],
        compact=bool(compact),
        spatial=spatial,
        filenames=[fsdecode(path) for path in filenames],
    )
    return StrainResults(_native.strain(request, arrays=(x, y, u, v, *physical)))
