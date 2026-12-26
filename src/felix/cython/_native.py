"""Internal NumPy adapter for the Felix C ABI."""

import cython
import numpy as np
from cython.cimports.felix.cython import felix as abi
from cython.cimports.libc.string import memcpy
from cython.cimports.numpy import PyArray_DATA, import_array, ndarray

import_array()


@cython.cfunc
def _buffer(array: ndarray) -> abi.CBuffer:
    return abi.CBuffer(data=PyArray_DATA(array), len=array.size)


@cython.cfunc
def _error():
    raw: cython.p_const_char = abi.felix_last_error()
    name = raw.decode("ascii")
    if name == "OutOfMemory":
        return MemoryError(name)
    if name in {
        "FileNotFound",
        "AccessDenied",
        "NotDir",
        "InputOutput",
        "OpenFailed",
        "ReadFailed",
    }:
        return OSError(name)
    return ValueError(name)


@cython.cfunc
def _read_result(handle: cython.p_void):
    frames: cython.size_t = 0
    points: cython.size_t = 0
    grid_x: cython.size_t = 0
    grid_y: cython.size_t = 0
    abi.felix_result_shape(
        handle,
        cython.address(frames),
        cython.address(points),
        cython.address(grid_x),
        cython.address(grid_y),
    )
    index: cython.size_t = 0
    view = cython.declare(abi.CArray)
    array: ndarray
    arrays = {}
    while abi.felix_result_array(handle, index, cython.address(view)):
        index += 1
        name = view.name.decode("ascii")
        if view.buffer.data == cython.NULL:
            arrays[name] = None
            continue
        dtype = (np.uint8, np.int32, np.float64)[view.kind - 1]
        array = np.empty(view.buffer.len, dtype=dtype)
        memcpy(PyArray_DATA(array), view.buffer.data, array.nbytes)
        arrays[name] = array
    return frames, points, grid_x, grid_y, arrays


@cython.cclass
class DicHandle:
    _handle: cython.p_void

    def __dealloc__(self):
        if self._handle != cython.NULL:
            abi.felix_release(self._handle)


def correlate(request: bytes, roi: ndarray, left=None, right=None):
    owner: DicHandle = DicHandle()
    left_buffer: abi.CBuffer = abi.CBuffer(data=cython.NULL, len=0)
    right_buffer: abi.CBuffer = abi.CBuffer(data=cython.NULL, len=0)
    if left is not None:
        left_buffer = _buffer(left)
    if right is not None:
        right_buffer = _buffer(right)
    owner._handle = abi.felix_correlate(
        request, _buffer(roi), left_buffer, right_buffer
    )
    if owner._handle == cython.NULL:
        raise _error()
    return owner, _read_result(owner._handle)


def strain(request: bytes, source: DicHandle = None, arrays=()):
    source_handle: cython.p_void = cython.NULL
    data = cython.declare(abi.CBuffer[8])
    buffers: cython.pointer(abi.CBuffer) = cython.NULL
    index: cython.int
    if source is not None:
        if source._handle == cython.NULL:
            raise ValueError("Missing DIC result")
        source_handle = source._handle
    else:
        if len(arrays) != 8:
            raise ValueError("Expected eight strain inputs")
        for index in range(8):
            if arrays[index] is None:
                data[index] = abi.CBuffer(data=cython.NULL, len=0)
            else:
                data[index] = _buffer(arrays[index])
        buffers = cython.address(data[0])
    handle: cython.p_void = abi.felix_strain(request, source_handle, buffers)
    if handle == cython.NULL:
        raise _error()
    try:
        return _read_result(handle)
    finally:
        abi.felix_release(handle)
