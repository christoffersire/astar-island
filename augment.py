"""D4 symmetry group augmentation for 40x40 grids and distributions."""
import numpy as np

def _rot0(g): return g.copy()
def _rot90(g): return np.rot90(g, 1).copy()
def _rot180(g): return np.rot90(g, 2).copy()
def _rot270(g): return np.rot90(g, 3).copy()
def _flip_h(g): return np.fliplr(g).copy()
def _flip_v(g): return np.flipud(g).copy()
def _flip_d1(g): return g.T.copy()
def _flip_d2(g): return np.rot90(g, 2).T.copy()

ALL_TRANSFORMS = [_rot0, _rot90, _rot180, _rot270, _flip_h, _flip_v, _flip_d1, _flip_d2]
INVERSE_TRANSFORMS = [_rot0, _rot270, _rot180, _rot90, _flip_h, _flip_v, _flip_d1, _flip_d2]

def augment_grid(grid, transform_idx):
    return ALL_TRANSFORMS[transform_idx](np.asarray(grid))

def augment_distribution(dist, transform_idx):
    d = np.asarray(dist)
    t = ALL_TRANSFORMS[transform_idx]
    return np.stack([t(d[:, :, c]) for c in range(d.shape[2])], axis=2)

def augment_pair(grid, dist):
    for i in range(8):
        yield augment_grid(grid, i), augment_distribution(dist, i)
