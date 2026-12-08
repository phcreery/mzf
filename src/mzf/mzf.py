import numpy as np
from scipy.spatial import ConvexHull, QhullError


def minimum_zone_flatness_3d(points):
    """
    Calculates the flatness of a set of points using the Minimum Zone method.

    Args:
        points: A numpy array of 3D coordinates (x, y, z) representing surface points.

    Returns:
        tuple: (min_distance, p1, p2, support_points, normal). p1 and p2 are points on
        the lower and upper plane, normal is the unit normal pointing from the lower
        to the upper plane, support_points are the 4 contact points that define
        the zone (3+1 facet/vertex or 2+2 edge/edge), lower plane first. min_distance is the flatness error.

    >>> import numpy as np
    >>> points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 0.5]])
    >>> min_distance, min_d1_point, min_d2_point, min_vertices, min_plane_normal = minimum_zone_flatness_3d(points)
    >>> print(f"Minimum distance: {min_distance}")
    Minimum distance: 0.5

    >>> points = np.array([
    ... [3.521, 2.15, -1.889],
    ... [8.66375, 2.15, -1.865],
    ... [13.8065, 2.15, -1.842],
    ... [18.94925, 2.15, -1.837],
    ... [24.092, 2.15, -1.847],
    ... [3.521, 5.15, -1.886],
    ... [8.66375, 5.15, -1.893],
    ... [13.8065, 5.15, -1.886],
    ... [18.94925, 5.15, -1.865],
    ... [24.092, 5.15, -1.837],
    ... [3.521, 8.15, -1.874],
    ... [8.66375, 8.15, -1.88],
    ... [13.8065, 8.15, -1.858],
    ... [18.94925, 8.15, -1.852],
    ... [24.092, 8.15, -1.825],
    ... [3.521, 11.15, -1.881],
    ... [8.66375, 11.15, -1.882],
    ... [13.8065, 11.15, -1.867],
    ... [18.94925, 11.15, -1.85],
    ... [24.092, 11.15, -1.831],
    ... [3.521, 14.15, -1.885],
    ... [8.66375, 14.15, -1.864],
    ... [13.8065, 14.15, -1.837],
    ... [18.94925, 14.15, -1.836],
    ... [24.092, 14.15, -1.85]
    ... ])
    >>> min_distance, min_d1_point, min_d2_point, min_vertices, min_plane_normal = minimum_zone_flatness_3d(points)
    >>> print(f"Minimum distance: {min_distance:.6f}")
    Minimum distance: 0.045250

    The minimum zone can be defined by two skew edges (one per plane), not
    only by a facet and a vertex. A tetrahedron shows this: the true width is
    1.0 (between edges AB and CD), whereas the best facet/vertex pair gives
    1.414.

    >>> points = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 1], [0, 1, 1]])
    >>> d, p1, p2, v, n = minimum_zone_flatness_3d(points)
    >>> print(f"Minimum distance: {d:.6f}, support points: {len(v)}")
    Minimum distance: 1.000000, support points: 4

    Every point must lie between the two planes (through p1 and p2, with
    the given normal), for random data too.

    >>> rng = np.random.default_rng(1)
    >>> ok = True
    >>> for _ in range(50):
    ...     pts = np.c_[rng.uniform(0, 10, (12, 2)), rng.normal(0, 0.1, 12)]
    ...     d, p1, p2, v, n = minimum_zone_flatness_3d(pts)
    ...     s = (pts - p1) @ n
    ...     ok &= bool(s.min() >= -1e-9 and s.max() <= d + 1e-9)
    ...     ok &= bool(abs((p2 - p1) @ n - d) < 1e-9)
    >>> ok
    True

    Points that are exactly coplanar (flat) have zero flatness.

    >>> flat = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1], [.5, .5, 1]])
    >>> minimum_zone_flatness_3d(flat)[0]
    0.0
    """

    points = np.asarray(points, dtype=np.float64)
    try:
        hull = ConvexHull(points)
    except QhullError:
        # degenerate input (all points coplanar or collinear): flatness is 0
        centered = points - points.mean(axis=0)
        normal = np.linalg.svd(centered)[2][-1]
        proj = points @ normal
        i_min, i_max = int(np.argmin(proj)), int(np.argmax(proj))
        return (
            float(proj[i_max] - proj[i_min]),
            points[i_min],
            points[i_max],
            points[[i_min, i_max]],
            normal,
        )
    vertices = points[hull.vertices]
    scale = float(np.ptp(vertices, axis=0).max())

    # Candidate directions. The minimum width of a point set is attained
    # along either (a) a hull facet normal (facet + opposite vertex) or
    # (b) the cross product of two hull edges (edge + opposite edge).
    # The width along any direction is max - min of the projections, so every
    # candidate encloses all points by construction.
    cand_dirs = []
    cand_support = []

    # (a) facets (triangles from qhull)
    idx = hull.simplices
    fn = np.cross(points[idx[:, 1]] - points[idx[:, 0]], points[idx[:, 2]] - points[idx[:, 0]])
    fn_norm = np.linalg.norm(fn, axis=1)
    keep = fn_norm > 1e-12 * scale**2
    for n, tri in zip(fn[keep] / fn_norm[keep, None], idx[keep]):
        cand_dirs.append(n)
        cand_support.append(points[tri])

    # (b) edge pairs
    edges = np.unique(
        np.sort(np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [0, 2]]]), axis=1),
        axis=0,
    )
    ev = points[edges[:, 1]] - points[edges[:, 0]]
    for i in range(len(edges)):
        cr = np.cross(ev[i], ev[i + 1 :])
        cr_norm = np.linalg.norm(cr, axis=1)
        ok = cr_norm > 1e-9 * np.linalg.norm(ev[i]) * np.linalg.norm(ev[i + 1 :], axis=1)
        for n, j in zip(cr[ok] / cr_norm[ok, None], np.nonzero(ok)[0] + i + 1):
            cand_dirs.append(n)
            cand_support.append(points[np.concatenate([edges[i], edges[j]])])

    dirs = np.array(cand_dirs)
    proj = dirs @ vertices.T  # (n_candidates, n_vertices)
    widths = proj.max(axis=1) - proj.min(axis=1)
    best = int(np.argmin(widths))

    normal = dirs[best]
    full_proj = points @ normal
    p1 = points[int(np.argmin(full_proj))]
    p2 = points[int(np.argmax(full_proj))]
    min_distance = float(full_proj.max() - full_proj.min())

    # Always report the 4 contact points of the zone: 3+1 for a facet case
    # (facet on one plane, single opposite point on the other) or 2+2 for an
    # edge-edge case. Ordered lower plane first, then upper plane.
    support = np.array(cand_support[best])
    if len(support) == 3:
        facet_h = float(np.mean(support @ normal))
        facet_on_lower = abs(facet_h - p1 @ normal) <= abs(facet_h - p2 @ normal)
        support = np.vstack([support, p2 if facet_on_lower else p1])
    order = np.argsort(support @ normal, kind="stable")
    support = support[order]

    return (
        min_distance,
        p1,
        p2,
        support,
        normal,
    )


# https://community.plotly.com/t/vectorial-planes/38787/3
def get_plane(normal, point, x, y):
    """
    constructs a finite plane given a normal vector and a point on the plane.
    """

    # Calculate the plane equation coefficients
    a, b, c = normal

    # Generate a grid of points for the plane
    x, y = np.meshgrid(x, y)
    z = (a * (point[0] - x) + b * (point[1] - y)) / c + point[2]

    # Create a surface plot for the plane
    return x, y, z


def minimum_zone_flatness_2d(points: np.ndarray) -> tuple:
    """
    Calculates the flatness of a set of points using the Minimum Zone method.

    Args:
        points: A numpy array of 2D coordinates (x, y) representing surface points.

    Returns:
        float: The flatness error (the minimum distance between two parallel lines enclosing all points).

    >>> import numpy as np
    >>> points = np.array([[0, 0], [10, 0], [5, 1]])
    >>> min_distance, min_d1_point, min_d2_point, min_vertices, min_plane_normal = minimum_zone_flatness_2d(points)
    >>> print(f"Minimum distance: {min_distance}")
    Minimum distance: 1.0
    """
    points = np.asarray(points, dtype=np.float64)
    try:
        hull = ConvexHull(points)
    except QhullError:
        # degenerate input (all points collinear): flatness is 0
        centered = points - points.mean(axis=0)
        normal = np.linalg.svd(centered)[2][-1]
        proj = points @ normal
        i_min, i_max = int(np.argmin(proj)), int(np.argmax(proj))
        return (
            float(proj[i_max] - proj[i_min]),
            points[i_min],
            points[i_max],
            points[[i_min, i_max]],
            normal,
        )
    vertices = points[hull.vertices]

    # In 2D the minimum width is attained along a hull edge normal
    # (edge + opposite vertex).
    edges = hull.simplices
    ev = points[edges[:, 1]] - points[edges[:, 0]]
    ev_norm = np.linalg.norm(ev, axis=1)
    keep = ev_norm > 0
    normals = np.c_[-ev[keep, 1], ev[keep, 0]] / ev_norm[keep, None]
    edges = edges[keep]

    proj = normals @ vertices.T
    widths = proj.max(axis=1) - proj.min(axis=1)
    best = int(np.argmin(widths))

    normal = normals[best]
    full_proj = points @ normal
    p1 = points[int(np.argmin(full_proj))]
    p2 = points[int(np.argmax(full_proj))]
    min_distance = float(full_proj.max() - full_proj.min())

    return (
        min_distance,
        p1,
        p2,
        points[edges[best]],
        normal,
    )


def create_line_from_point_and_normal_2d(point, normal, length=10):
    """
    Creates points representing a 2D line given a point on the line and its normal vector.

    Args:
        point (tuple): A tuple (x, y) representing a point on the line.
        normal (tuple): A tuple (Nx, Ny) representing the normal vector to the line.
        length (float): The desired length of the line segment to generate for plotting.

    Returns:
        tuple: Two lists (x_coords, y_coords) representing the x and y coordinates
               of the two endpoints of the generated line segment.
    """
    # px, py = point
    nx, ny = normal

    # The direction vector of the line is perpendicular to the normal vector.
    # If normal is (nx, ny), then a perpendicular vector is (-ny, nx) or (ny, -nx).
    # We'll use (-ny, nx)
    direction_vector = np.array([-ny, nx])

    # Normalize the direction vector
    direction_vector_normalized = direction_vector / np.linalg.norm(direction_vector)

    # Calculate two points on the line for plotting
    # One point in the positive direction and one in the negative direction
    p1 = np.array(point) - direction_vector_normalized * (length / 2)
    p2 = np.array(point) + direction_vector_normalized * (length / 2)

    return p1, p2
