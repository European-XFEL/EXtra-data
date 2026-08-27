import h5py
import numpy as np
import pytest

from extra_data import btree


def make_datasets(f):
    rng = np.random.default_rng(1)
    # Thousands of 1-entry chunks make a tree several levels deep
    f.create_dataset('frames', data=rng.integers(0, 100, (5000, 8, 4), dtype=np.int16),
                     chunks=(1, 8, 4), maxshape=(None, 8, 4), compression='gzip', shuffle=True)
    # Chunks dividing up a later dimension too, like raw AGIPD's (50, 1, 512, 128)
    f.create_dataset('split', data=rng.integers(0, 100, (700, 2, 6), dtype=np.uint16),
                     chunks=(50, 1, 6), maxshape=(None, 2, 6))
    # Some chunks never written
    d = f.create_dataset('sparse', shape=(1000, 3), dtype='f8', chunks=(7, 3))
    d[100:200] = 1
    d[900:] = 2
    f.create_dataset('unwritten', shape=(100, 4), dtype='f4', chunks=(10, 4))
    f.create_dataset('empty', shape=(0, 4), maxshape=(None, 4), dtype='f4', chunks=(10, 4))
    # Creation order tracked, which adds a field to version 2 message headers
    g = f.create_group('ordered', track_order=True)
    g.create_dataset('d', data=np.arange(300.).reshape(100, 3), chunks=(9, 3), track_order=True)
    # Attributes added later push messages into continuation blocks
    d = f.create_dataset('attrs', data=np.arange(400).reshape(200, 2), chunks=(3, 2))
    for i in range(8):
        d.attrs[f'attribute_{i}'] = np.arange(50) + i


def h5py_chunks(dset):
    infos = []
    dset.id.chunk_iter(infos.append)
    offsets = np.array([i.chunk_offset for i in infos], dtype=np.uint64).reshape(-1, dset.ndim)
    return (offsets, [i.byte_offset for i in infos], [i.size for i in infos],
            [i.filter_mask for i in infos])


def check_chunks(got, expected):
    # Both in the order of the chunk offsets
    for g, e in zip(got, expected):
        np.testing.assert_array_equal(np.asarray(g, dtype=np.uint64), np.asarray(e, dtype=np.uint64))


# The default (oldest) format, like proc files, and 1.8's, which has version 2
# object headers but still version 1 B-trees, like raw files.
@pytest.mark.parametrize('libver', ['earliest', 'v108'])
def test_matches_hdf5(tmp_path, libver):
    path = tmp_path / 'test.h5'
    with h5py.File(path, 'w', libver=(libver, 'v108')) as f:
        make_datasets(f)

    with open(path, 'rb') as raw, h5py.File(path, 'r') as f:
        fd = raw.fileno()
        for name in ['frames', 'split', 'sparse', 'unwritten', 'empty', 'ordered/d', 'attrs']:
            dset = f[name]
            tree = btree.ChunkTree(fd, f, name, dset)
            assert tree.chunk_shape == dset.chunks
            expected = h5py_chunks(dset)
            check_chunks(tree.chunks(fd), expected)

            # A range finds exactly the chunks holding those entries
            first, stop = len(dset) // 3, 2 * len(dset) // 3
            starts = expected[0][:, 0].astype(np.int64)
            sel = (starts + dset.chunks[0] > first) & (starts < stop)
            check_chunks(tree.chunks(fd, first, stop), [np.asarray(e)[sel] for e in expected])


def test_newer_index_unsupported(tmp_path):
    path = tmp_path / 'test.h5'
    with h5py.File(path, 'w', libver='latest') as f:
        make_datasets(f)

    with open(path, 'rb') as raw, h5py.File(path, 'r') as f:
        with pytest.raises(btree.UnsupportedDataset, match='layout message version'):
            btree.ChunkTree(raw.fileno(), f, 'frames', f['frames'])


@pytest.mark.parametrize('path', ['linked', 'linked_group/data', 'soft'])
def test_header_address_through_links(tmp_path, path):
    with h5py.File(tmp_path / 'target.h5', 'w') as f:
        f.create_dataset('group/data', data=np.arange(100), chunks=(10,))
        # Something else where a path in main.h5 would lead in this file
        f.create_dataset('soft', data=np.arange(10), chunks=(5,))
    with h5py.File(tmp_path / 'main.h5', 'w') as f:
        f['linked'] = h5py.ExternalLink('target.h5', 'group/data')
        f['linked_group'] = h5py.ExternalLink('target.h5', 'group')
        f['soft'] = h5py.SoftLink('/linked')

    with h5py.File(tmp_path / 'main.h5', 'r') as f:
        dset = f[path]
        assert btree.header_address(f, path, dset) == h5py.h5o.get_info(dset.id).addr
