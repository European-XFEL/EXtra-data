"""Test the decompression machinery"""

import h5py
import numpy as np

from extra_data.compression import (
    DeflateDecompressor, ShuffleDeflateDecompressor,
    dataset_decompressor, filter_ids,
)


def unpack_first_chunk(decomp, ds):
    filter_mask, data = ds.id.read_direct_chunk((0, 0))
    out = np.zeros(ds.chunks, dtype=ds.dtype)
    flags = decomp.chunk_flags(np.array([filter_mask]))
    table = np.array([[0, len(data), 0, out.nbytes, flags[0]]], dtype=np.int64)
    decomp.unpack_chunks(data, table, out)
    return out


def test_deflate(tmp_path):
    f = h5py.File(tmp_path / 'test.h5', 'w')
    # Shuffling single-byte data is a no-op
    arr = np.arange(200, dtype=np.uint8).reshape(4, 50)
    ds = f.create_dataset('d', data=arr, chunks=(4, 10), shuffle=True, compression='gzip')
    assert filter_ids(ds) == [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]

    decomp = dataset_decompressor(ds)
    assert type(decomp) is DeflateDecompressor
    np.testing.assert_array_equal(unpack_first_chunk(decomp, ds), arr[:, :10])


def test_shuffle_deflate(tmp_path):
    f = h5py.File(tmp_path / 'test.h5', 'w')
    arr = np.arange(200, dtype=np.uint32).reshape(4, 50)
    ds = f.create_dataset('d', data=arr, chunks=(4, 10), shuffle=True, compression='gzip')
    assert filter_ids(ds) == [h5py.h5z.FILTER_SHUFFLE, h5py.h5z.FILTER_DEFLATE]

    decomp = dataset_decompressor(ds)
    assert type(decomp) is ShuffleDeflateDecompressor
    np.testing.assert_array_equal(unpack_first_chunk(decomp, ds), arr[:, :10])
