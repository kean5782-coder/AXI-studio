# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Rasterize a bank of trained solder contours at the sample's pixel centres."""

import math

import numpy as np
from shapely import contains_xy, get_coordinate_dimension, is_valid, to_ragged_array
from shapely.affinity import affine_transform

from cad import xy


def raster(geom, bounds):
    x0, y0, x1, y1 = bounds
    return contains_xy(geom, np.arange(x0, x1)[None, :]+.5, np.arange(y0, y1)[:, None]+.5)


class ContourBank:
    def __init__(self, geometries, *, validated=False):
        self.geometries = geometries
        self.vertices = None
        if (len(geometries) < 2 or any(g.geom_type != 'Polygon' or g.is_empty for g in geometries)
                or np.any(get_coordinate_dimension(geometries) != 2) or (not validated and not np.all(is_valid(geometries)))):
            return
        _, vertices, (rings, polygons) = to_ragged_array(geometries)
        self.vertices = vertices.T
        self.starts = rings[polygons[:-1]]
        self.ids = np.repeat(np.arange(len(geometries)), np.diff(rings[polygons]))
        # Each ring has its own closing vertex. Never connect two separate rings.
        edges = np.ones(len(vertices), bool)
        edges[rings[1:]-1] = False
        self.edges = np.flatnonzero(edges)

    def individual(self, matrix, ignore):
        height, width = ignore.shape
        for i, geometry in enumerate(self.geometries):
            geom = affine_transform(geometry, matrix)
            x0, y0, x1, y1 = geom.bounds
            if 0 < x0 and 0 < y0 and x1 < width and y1 < height:
                l,t,r,b = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
                mask = raster(geom, (l,t,r,b)) & ~ignore[t:b,l:r]
                area = np.count_nonzero(mask)
                if area >= 9:
                    yield i, l, t, mask, area

    def masks(self, matrix, ignore):
        if self.vertices is None:
            return self.individual(matrix, ignore)
        x, y = xy(matrix, self.vertices)
        height, width = ignore.shape
        if not (x.min() > 0 and y.min() > 0 and x.max() < width and y.max() < height):
            return self.individual(matrix, ignore)
        left = np.floor(np.minimum.reduceat(x, self.starts)).astype(int)
        top = np.floor(np.minimum.reduceat(y, self.starts)).astype(int)
        right = np.ceil(np.maximum.reduceat(x, self.starts)).astype(int)
        bottom = np.ceil(np.maximum.reduceat(y, self.starts)).astype(int)
        l,t,r,b = left.min(), top.min(), right.max(), bottom.max()
        n = len(left)
        if n*(r-l+1)*(b-t) > 1_000_000:
            return self.individual(matrix, ignore)

        # At each scanline, toggle at edges as we pass their intersections. Even/odd
        # parity handles holes and concavities. GEOS resolves pixel centres on or
        # within round-off of an edge, including horizontal edges and ring vertices.
        edges = self.edges
        first = np.ceil(np.minimum(y[edges], y[edges+1])-.5).astype(int)
        stop = np.ceil(np.maximum(y[edges], y[edges+1])-.5).astype(int)
        counts = stop-first
        ends = counts.cumsum()
        if ends[-1] > 250_000:
            return self.individual(matrix, ignore)
        edge = np.repeat(edges, counts)
        row = np.arange(ends[-1]) + np.repeat(stop-ends, counts)
        cross = x[edge] + (row+.5-y[edge])/(y[edge+1]-y[edge])*(x[edge+1]-x[edge])
        eps = 64*np.finfo(float).eps*max(width, height)
        uncertain = np.zeros(n, bool)
        uncertain[self.ids[np.abs((y-.5)-np.rint(y-.5)) <= eps]] = True
        uncertain[self.ids[edge[np.abs((cross-.5)-np.rint(cross-.5)) <= eps]]] = True
        slab = np.zeros((n, b-t, r-l+1), 'uint8')
        np.bitwise_xor.at(slab, (self.ids[edge], row-t, np.ceil(cross-.5).astype(int)-l), 1)
        np.bitwise_xor.accumulate(slab, axis=2, out=slab)
        masks = slab[:, :, :-1].view(bool)
        for i in np.flatnonzero(uncertain):
            bounds = left[i], top[i], right[i], bottom[i]
            masks[i, top[i]-t:bottom[i]-t, left[i]-l:right[i]-l] = raster(
                affine_transform(self.geometries[i], matrix), bounds)
        masks &= ~ignore[t:b,l:r]
        areas = np.count_nonzero(masks, axis=(1,2))
        return [(int(i), left[i], top[i], masks[i, top[i]-t:bottom[i]-t, left[i]-l:right[i]-l], areas[i])
                for i in np.flatnonzero(areas >= 9)]
