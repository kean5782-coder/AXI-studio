# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Rasterize the visible Gerber outlines in one image for the Tk board view."""

import cv2
import numpy as np
from PIL import Image, ImageColor
from shapely import STRtree, get_coordinates, get_num_coordinates, get_parts, get_rings, get_type_id, simplify


class MaskOutlines:
    def __init__(self, board):
        parts, pad = get_parts(board.tree.geometries, return_index=True)
        while np.any(get_type_id(parts) >= 6):  # nested MultiPolygons and GeometryCollections
            parts, parent = get_parts(parts, return_index=True)
            pad = pad[parent]
        rings, part = get_rings(parts, return_index=True)
        self.index = STRtree(rings)
        self.keys = np.asarray(board.keys, dtype=object)[pad[part]]
        self.overview = None

    def image(self, view, visible, styles, background):
        width, height = view.winfo_width(), view.winfo_height()
        if isinstance(background, Image.Image):
            pixels = np.array(background)
        else:
            pixels = np.empty((height, width, 3), np.uint8)
            pixels[:] = ImageColor.getrgb(background)
        rings = self.index.geometries
        if view.scale <= 20:
            # At this scale the overview differs from the exact outline by at most 0.3 px.
            if self.overview is None:
                self.overview = simplify(rings, .015, preserve_topology=False)
            rings = self.overview
        groups = {}
        for i in self.index.query(visible):
            style = styles(self.keys[i])
            if style is not None:
                groups.setdefault(style, []).append(i)
        for (bottom, color, thickness), indices in sorted(groups.items(), key=lambda g: not g[0][0]):
            group = rings.take(indices)
            points = get_coordinates(group)
            x, y = points.T
            coords = np.column_stack((view.ox + view.scale * (view.cos*x - view.sin*y),
                                      view.oy + view.sign*view.scale * (view.sin*x + view.cos*y)))
            ends = get_num_coordinates(group).cumsum()
            rgb = ImageColor.getrgb(color)
            if bottom:
                draw_dashed(pixels, coords, ends, rgb, thickness)
            else:
                points = np.rint(coords).clip(-2**30, 2**30).astype(np.int32)
                cv2.polylines(pixels, np.split(points, ends[:-1]), False, rgb, thickness)
        return Image.fromarray(pixels)


def draw_dashed(image, points, ends, color, width):
    """Split visible edges into 5 px strokes with 2 px gaps, restarting at each ring."""
    starts = np.r_[0, ends[:-1]]
    delta = np.diff(points, axis=0, append=points[-1:])
    delta[ends-1] = 0  # no edge from one ring to the next
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    short = np.add.reduceat(lengths, starts) <= 5
    if short.any():
        small = np.repeat(short, ends-starts)
        sizes = (ends-starts)[short]
        dots = np.rint(points[small]).clip(-2**30, 2**30).astype(np.int32)
        cv2.polylines(image, np.split(dots, sizes.cumsum()[:-1]), False, color, width)
        if short.all():
            return
        ends = (ends-starts)[~short].cumsum()
        starts = np.r_[0, ends[:-1]]
        points, lengths, delta = points[~small], lengths[~small], delta[~small]
    distances = np.r_[0., lengths.cumsum()[:-1]]
    phase = (distances - np.repeat(distances[starts], ends-starts)) % 7
    h, w = image.shape[:2]
    other = points + delta
    visible = ((np.minimum(points, other) <= (w+width, h+width)).all(axis=1)
               & (np.maximum(points, other) >= -width).all(axis=1) & (lengths > 0))
    points, phase, lengths = points[visible], phase[visible], lengths[visible]
    direction = delta[visible] / lengths[:, None]
    # Limit even a board-length edge at maximum zoom to the viewport's diagonal.
    middle = (((w/2, h/2) - points) * direction).sum(axis=1)
    radius = np.hypot(w, h)/2 + width
    lo, hi = np.maximum(0, middle-radius), np.minimum(lengths, middle+radius)
    first = 7*np.floor((lo+phase)/7) - phase
    count = np.maximum(0, np.ceil((hi-first)/7)).astype(np.intp)
    edge = np.repeat(np.arange(len(count)), count)
    offset = np.arange(len(edge)) - np.repeat(count.cumsum()-count, count)
    start = first[edge] + 7*offset
    # OpenCV includes both endpoints and extends a thick stroke by its round caps.
    cap = width // 2
    stop = np.minimum(start+4-cap, hi[edge])
    start = np.maximum(start+cap, lo[edge])
    keep = start < stop
    edge = edge[keep]
    segments = points[edge, None] + direction[edge, None] * np.stack((start[keep], stop[keep]), axis=1)[:, :, None]
    cv2.polylines(image, list(np.rint(segments).astype(np.int32)), False, color, width)
