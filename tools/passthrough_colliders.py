# SPDX-License-Identifier: Apache-2.0
"""Bake convex cells from the generated visual mesh. Section calculations use millimetres."""
import json
import sys

try:
    import numpy as np
    import shapely
    from shapely import build_area
    from shapely.geometry import MultiPoint, Point, Polygon, box
    from shapely.ops import triangulate
except ImportError as error:
    sys.exit(f"Passthrough collider baking needs NumPy and Shapely 2. "
             f"Install them with {sys.executable} -m pip install numpy 'shapely>=2,<3' ({error})")


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return xy @ np.array([[c, s], [-s, c]])


FIT_MARGIN_MM = 0.18
MERGE_TOLERANCE_MM = 0.22
SECTION_STEP_MM = 5.0

class Sections:
    """Intersect triangles with horizontal planes; weld the cut edges into polygons with holes."""

    def __init__(self, vertices, faces, pitch):
        self.vertices = vertices
        self.faces = faces
        self.turn = 2 * np.pi / pitch
        heights = vertices[:, 2][faces]
        self.low, self.high = heights.min(axis=1), heights.max(axis=1)

    def at(self, height, phase):
        faces = self.faces[(self.low < height) & (self.high > height)]
        triangles = self.vertices[faces]
        above = triangles[:, :, 2] > height
        # Start at the isolated corner on one side of the plane and intersect both crossing edges.
        row = np.arange(len(faces))
        corner = np.where(above == (above.sum(axis=1) == 1)[:, None])[1]
        start = triangles[row, corner]
        delta = triangles[row[:, None], (corner[:, None] + [1, 2]) % 3] - start[:, None]
        t = (height - start[:, 2, None]) / delta[:, :, 2]
        lines = start[:, None, :2] + t[:, :, None] * delta[:, :, :2]
        lines = rotate(lines, -(self.turn * height + phase)).round(6)
        area = build_area(shapely.multilinestrings(lines))
        if area.is_empty:
            raise ValueError(f"could not close the visual mesh section at {height:g} mm")
        return area


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        if not geometry.is_empty and geometry.area > 0.005:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from polygons(child)


def convex_tiles(profile, reach):
    """Partition one untwisted lobe. Limit radial span so a twisted hull cannot bridge a flute."""
    tiles = []
    # Work inside the source outline; bound the bulge when merging adjacent triangles.
    for x in range(0, reach, 8):
        for part in polygons(profile.intersection(box(x, -reach, x + 8, reach))):
            limit = part.buffer(MERGE_TOLERANCE_MM)
            if limit.covers(part.convex_hull):
                tiles.append(part.convex_hull)
                continue
            cells = [t for t in triangulate(part) if part.covers(t)]
            if sum(t.area for t in cells) < part.area * 0.997:
                raise ValueError("triangulation leaves a gap in the lobe section")
            # Merge only across an edge and only while the hull stays within the fit tolerance.
            for i in range(len(cells)):
                if cells[i] is None:
                    continue
                for j in range(i):
                    if cells[j] is None or not cells[i].touches(cells[j]):
                        continue
                    combined = cells[i].union(cells[j])
                    if combined.geom_type == "Polygon" and limit.covers(combined.convex_hull):
                        cells[i], cells[j] = combined, None
            tiles.extend(cell.convex_hull for cell in cells if cell is not None)
    return tiles


def collision_hulls(cuts, sleeve, petals, root_radius):
    phase = np.pi / petals if sleeve else 0.0
    reach = int(8 * np.ceil((1 + np.linalg.norm(cuts.vertices[:, :2], axis=1).max()) / 8))
    slope = np.tan(np.pi / petals)
    sector = Polygon([(0, 0), (reach, -reach * slope), (reach, reach * slope)])
    nominal = cuts.at(2.123, phase).buffer(-FIT_MARGIN_MM).intersection(sector).simplify(0.09)
    height = cuts.vertices[:, 2].max()
    if not sleeve:
        # A shared coaxial solid closes the roots of the fins and follows the rounded tip.
        nominal = nominal.intersection(box(np.floor(root_radius), -reach, reach, reach))
        angles = np.arange(16) * 2 * np.pi / 16
        circle = np.column_stack((np.cos(angles), np.sin(angles)))
        rings = []
        for z in [0, *np.arange(5, height, 5), height - 0.5, height]:
            if z == height:
                cap = cuts.vertices[cuts.vertices[:, 2] == height, :2]
                radius = np.linalg.norm(cap, axis=1).max()
            else:
                section = cuts.at(max(2.123, z + 0.000013), phase)
                radius = min(root_radius - FIT_MARGIN_MM, section.boundary.distance(Point(0, 0)))
            rings.append(np.column_stack((radius * circle, np.full(len(circle), z))))
        yield np.concatenate(rings), 1
    tiles = convex_tiles(nominal, reach)
    levels = np.linspace(0, height, int(np.ceil(height / SECTION_STEP_MM)) + 1)

    def caps(z):
        # Avoid a coplanar triangle when cutting a closed end of the print.
        sample = np.clip(z + 0.000013, 0.035, height - 0.035)
        section = cuts.at(sample, phase)
        result = []
        for tile in tiles:
            patch = section.intersection(tile).convex_hull.simplify(0.09)
            points = np.empty((0, 3))
            if patch.geom_type == "Polygon" and not patch.is_empty and patch.area > 0.015:
                xy = rotate(np.asarray(patch.exterior.coords)[:-1], cuts.turn * z + phase)
                points = np.column_stack((xy, np.full(len(xy), z)))
            result.append(points)
        return result

    lower = caps(0)
    for lo, hi in zip(levels, levels[1:]):
        upper = caps(hi)
        # A tile that ends on the cone wall can die inside a slab. Follow it to the
        # last nonempty section instead of chopping a layer off the taper.
        intermediate = []
        if any(len(a) and not len(b) for a, b in zip(lower, upper)):
            intermediate = [caps(lo + (hi - lo) * t) for t in (0.25, 0.5, 0.75)]
        for i, (a, b) in enumerate(zip(lower, upper)):
            if len(a):
                if not len(b):
                    b = next((cap[i] for cap in reversed(intermediate) if len(cap[i])), b)
                if len(b):
                    yield np.concatenate((a, b)), petals
        lower = upper



def check_fit(cuts, cells, petals, sleeve):
    """Measure the union of convex-cell slices against the triangle mesh that supplied them."""
    phase = np.pi / petals if sleeve else 0
    spans = [(points[:, 2].min(), points[:, 2].max(), points, copies) for points, copies in cells]
    covered = outside = total = 0.0
    for height in np.arange(1.3, cuts.vertices[:, 2].max(), 4.0):
        visual = cuts.at(height, phase)
        pieces = []
        for low, high, points, copies in spans:
            if not low < height < high:
                continue
            # The convex hull of the intersections of all vertex pairs across the plane
            # is the exact cross-section, even when some of those pairs are interior.
            a = points[points[:, 2] <= height][:, None, :]
            b = points[points[:, 2] > height][None, :, :]
            delta = b - a
            xy = (a[:, :, :2] + delta[:, :, :2] * ((height - a[:, :, 2]) / delta[:, :, 2])[:, :, None]).reshape(-1, 2)
            polygon = MultiPoint(xy).convex_hull
            if polygon.geom_type != "Polygon":
                continue
            corners = np.asarray(polygon.exterior.coords)[:-1]
            for k in range(copies):
                angle = k * 2 * np.pi / copies - cuts.turn * height - phase
                pieces.append(Polygon(rotate(corners, angle)))
        collision = shapely.union_all(pieces)
        intersection = collision.intersection(visual).area
        total += visual.area
        covered += intersection
        outside += collision.area - intersection
    # Bound both missing material and intrusion into the mating piece.
    minimum = 0.91 if sleeve else 0.94
    if covered / total < minimum or outside / total > 0.025:
        raise ValueError(f"convex fit failed: coverage {covered / total:.1%}, outside {outside / total:.1%}")


def solid_inertia(vertices, faces, density):
    """Integrate the signed tetrahedra of the closed visual mesh, in SI units."""
    triangles = vertices[faces] * 0.001
    a, b, c = triangles.transpose(1, 0, 2)
    volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    volume = volumes.sum()
    if volume <= 0:
        raise ValueError("expected an outward-wound solid with positive volume")
    sums = a + b + c
    com = np.einsum("i,ij->j", volumes, sums) / (4 * volume)
    second = (np.einsum("i,ij,ik->jk", volumes, sums, sums)
              + np.einsum("i,inj,ink->jk", volumes, triangles, triangles)) / 20
    second -= volume * np.outer(com, com)
    inertia = density * (np.trace(second) * np.eye(3) - second)
    return dict(mass=density * volume, com=com.tolist(), inertia=inertia.ravel().tolist())


def main():
    data = json.load(sys.stdin)
    # The viewer consumes float32 positions. Slice those exact coordinates.
    vertices = np.asarray(data["vertices"], dtype=np.float32).astype(float) * 1000
    faces = np.asarray(data["indices"], dtype=np.int32).reshape(-1, 3)
    cuts = Sections(vertices, faces, data["lead"])
    cells = list(collision_hulls(cuts, data["sleeve"], data["petals"], data["root"]))
    check_fit(cuts, cells, data["petals"], data["sleeve"])
    result = {"cells": [[points.tolist(), copies] for points, copies in cells]}
    if not data["sleeve"]:
        result["inertia"] = solid_inertia(vertices, faces, 650)
    json.dump(result, sys.stdout, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
