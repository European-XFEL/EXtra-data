from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from extra_data import H5File, RunDirectory, direct_read, voview
from extra_data.read_machinery import ReadOp

from . import make_examples

SRC = 'SPB_DET_AGIPD1M-1/DET/0CH0:xtdf'


def assert_direct(kd, roi=(), dtype=None, threads=4):
    # Reading with a number of threads raises if the direct reader can't do it
    expected = kd.ndarray(roi=roi, parallel=0)
    if dtype is None:
        out = kd.ndarray(roi=roi, parallel=threads)
    else:
        # h5py converts for the first read, the direct reader for the second
        expected = kd.ndarray(roi=roi, parallel=0, out=np.zeros(expected.shape, dtype))
        out = kd.ndarray(roi=roi, parallel=threads, out=np.zeros(expected.shape, dtype))

    np.testing.assert_array_equal(out, expected)


# Uncompressed chunked, gzip chunked, and contiguous, respectively
@pytest.mark.parametrize('key', ['image.data', 'image.mask', 'image.gain'])
@pytest.mark.parametrize('threads', [1, 4, 32])
def test_layouts(mock_small_agipd_proc_run, key, threads):
    assert_direct(RunDirectory(mock_small_agipd_proc_run)[SRC, key], threads=threads)


@pytest.mark.parametrize('roi', [
    np.s_[8:24],        # A band of rows
    np.s_[:16, :8],     # Part of each row as well
    np.s_[::4],         # Strided
    np.s_[5],           # A single row, dropping that dimension
    np.s_[[1, 3, 7]],   # Arbitrary rows
    np.s_[:, 2:6],      # Columns only, so whole rows are read
    np.s_[..., 2:6],    # The last dimension only
])
@pytest.mark.parametrize('key', ['image.data', 'image.mask'])
def test_roi(mock_small_agipd_proc_run, key, roi):
    assert_direct(RunDirectory(mock_small_agipd_proc_run)[SRC, key], roi=roi)


@pytest.mark.parametrize('key', ['image.data', 'image.mask'])
def test_dtype_conversion(mock_small_agipd_proc_run, key):
    assert_direct(RunDirectory(mock_small_agipd_proc_run)[SRC, key], dtype=np.float64)


@pytest.mark.parametrize('key', ['image.data', 'image.mask'])
def test_train_selection(mock_small_agipd_proc_run, key):
    # Scattered trains give many separate reads that can share an HDF5 chunk
    kd = RunDirectory(mock_small_agipd_proc_run)[SRC, key].select_trains(np.s_[::3])
    assert_direct(kd)
    assert_direct(kd, roi=np.s_[:16])


def test_virtual_overview(tmp_path):
    # Its own run, because this test closes the files
    make_examples.make_small_agipd_proc_run(tmp_path)
    overview = tmp_path / 'overview.h5'
    run = RunDirectory(tmp_path)
    voview.VirtualOverviewFileWriter(overview, run).write()

    # HDF5 won't resolve a VDS mapping onto a file this process has open, so
    # the parallel=0 reads in assert_direct need these closed.
    for file in run.files:
        file.close()
    del run

    kd = H5File(overview)[SRC, 'image.data']
    assert kd.files[0].file[kd.hdf5_data_path].is_virtual
    assert_direct(kd)
    assert_direct(kd, roi=np.s_[:16, :8])
    assert_direct(kd.select_trains(np.s_[::3]))


def test_falls_back_without_data(mock_small_agipd_proc_run):
    # A dataset with no chunks allocated falls back to h5py
    kd = RunDirectory(mock_small_agipd_proc_run)[SRC, 'image.length']
    out = np.zeros(kd.shape, kd.dtype)

    assert not direct_read.read(out, kd._read_ops())
    np.testing.assert_array_equal(out, kd.ndarray(parallel=0))

    # Requiring the direct reader throws
    with pytest.raises(direct_read.UnsupportedDataset, match='not allocated'):
        kd.ndarray(parallel=4)


def read_plain(path, ds_path, dtype=None, roi=()):
    # Checks the direct reader against h5py for a dataset in a plain HDF5 file,
    # returning whether it read the data itself.
    with h5py.File(path, 'r') as f:
        file = SimpleNamespace(filename=str(path), file=f, _direct_read_cache={})
        dset = f[ds_path]
        ops = [ReadOp(file, ds_path, 0, 0, len(dset))]

        expected = np.zeros(dset[(np.s_[:],) + roi].shape, dtype or dset.dtype)
        direct_read.read(expected, ops, roi, parallel=0)
        out = np.zeros_like(expected)
        was_direct = direct_read.read(out, ops, roi)

    np.testing.assert_array_equal(out, expected)
    return was_direct


def test_plain_hdf5(tmp_path):
    # Layouts EXtra-data doesn't write itself
    with h5py.File(tmp_path / 'target.h5', 'w') as f:
        f['data'] = np.array([101, 102, 103])

    with h5py.File(tmp_path / 'main.h5', 'w') as f:
        # At the same offset as target.h5's data
        f['data'] = np.array([-1, 256, 1000], dtype=np.int16)

        f['3d'] = np.arange(3 * 2 * 4 * 4).reshape(3, 2, 4, 4)

        f['linked'] = h5py.ExternalLink(str(tmp_path / 'target.h5'), 'data')

        layout = h5py.VirtualLayout((3,), dtype=np.int16)
        layout[:] = h5py.VirtualSource('.', 'data', shape=(3,))
        f.create_virtual_dataset('same_file', layout)

        layout = h5py.VirtualLayout((3,), dtype=np.int16)
        layout[:] = h5py.VirtualSource(str(tmp_path / 'missing.h5'), 'data', shape=(3,))
        f.create_virtual_dataset('missing', layout, fillvalue=-1)

    path = tmp_path / 'main.h5'
    assert read_plain(path, '3d', roi=np.s_[..., 0])
    assert read_plain(path, '3d', roi=np.s_[1, ..., 2])
    assert read_plain(path, 'linked')
    assert read_plain(path, 'same_file')
    assert not read_plain(path, 'missing')  # HDF5 gives the fill value
    assert not read_plain(path, 'data', np.uint8)  # HDF5 clamps, numpy wraps


@pytest.mark.parametrize('libver', ['earliest', 'v108', 'latest'])
def test_chunk_index_formats(tmp_path, libver):
    # Version 1 B-trees are read by the btree module, newer indexes through HDF5
    path = tmp_path / 'test.h5'
    with h5py.File(path, 'w', libver=libver) as f:
        f.create_dataset('fixed', data=np.arange(4000).reshape(1000, 4), chunks=(1, 4))
        f.create_dataset('growing', data=np.arange(4000).reshape(1000, 4), chunks=(3, 4),
                         maxshape=(None, 4), compression='gzip')

    assert read_plain(path, 'fixed')
    assert read_plain(path, 'growing')
    assert read_plain(path, 'growing', roi=np.s_[1:3,])


def test_user_block(tmp_path):
    # Addresses in the file's metadata count from the end of the user block
    path = tmp_path / 'test.h5'
    data = np.arange(4000).reshape(1000, 4)
    with h5py.File(path, 'w', userblock_size=1024) as f:
        f.create_dataset('contiguous', data=data)
        f.create_dataset('chunked', data=data, chunks=(10, 4))
        f.create_dataset('compressed', data=data, chunks=(10, 4), compression='gzip')

    assert read_plain(path, 'contiguous')
    assert read_plain(path, 'chunked')
    assert read_plain(path, 'compressed')


def test_concurrent_reads(tmp_path):
    # Reads on different threads share what's known about a dataset's chunks,
    # e.g. the parts of a Dask array
    path = tmp_path / 'test.h5'
    data = np.random.default_rng(0).integers(0, 100, (4000, 4), dtype=np.int32)
    with h5py.File(path, 'w') as f:
        f.create_dataset('d', data=data, chunks=(1, 4), compression='gzip')

    with h5py.File(path, 'r') as f:
        file = SimpleNamespace(filename=str(path), file=f, _direct_read_cache={})

        def read_some(seed):
            for first in np.random.default_rng(seed).integers(0, 3900, 20).tolist():
                out = np.zeros((100, 4), dtype=np.int32)
                assert direct_read.read(out, [ReadOp(file, 'd', first, 0, 100)], parallel=1)
                np.testing.assert_array_equal(out, data[first:first + 100])

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(read_some, range(8)))


def test_compressed_spans(tmp_path, monkeypatch):
    # Compressed chunks stored back to back are read together, in spans split
    # where they cross a multiple of SPLIT_BYTES
    monkeypatch.setattr(direct_read, 'SPLIT_BYTES', 200)
    path = tmp_path / 'test.h5'
    data = np.random.default_rng(0).integers(0, 100, (300, 4), dtype=np.int32)
    with h5py.File(path, 'w') as f:
        f.create_dataset('d', data=data, chunks=(1, 4), compression='gzip', shuffle=True)

    assert read_plain(path, 'd')
    assert read_plain(path, 'd', roi=np.s_[1:3,])

    with h5py.File(path, 'r') as f:
        file = SimpleNamespace(filename=str(path), file=f, _direct_read_cache={})
        with direct_read.Planner(data.dtype, ()) as planner:
            jobs = planner.plan([ReadOp(file, 'd', 0, 0, 300)])

    # Several chunks to a job, but not all in one
    assert 1 < len(jobs) < 100


@pytest.mark.parametrize('kwargs', [
    dict(),
    dict(roi=np.s_[:16, :8]),
    dict(module_gaps=True),
    dict(astype=np.float64),
])
def test_multimod_detector(mock_small_agipd_proc_run, kwargs):
    # Detector data is read for all of the modules in one pass
    from extra_data.components import AGIPD1M

    det = AGIPD1M(RunDirectory(mock_small_agipd_proc_run), raw=False)
    for kd in [det['image.data'], det['image.data'].select_pulses(np.s_[::2])]:
        np.testing.assert_array_equal(kd.ndarray(parallel=4, **kwargs),
                                      kd.ndarray(parallel=0, **kwargs))
