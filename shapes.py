"""
Parametric shape generators for ball-tracing mode.

Every function returns a list of (x, y) waypoints in pixel coordinates
relative to the platform center (0, 0).

Parameters:
    scale      — overall size in pixels (meaning varies per shape)
    num_points — number of waypoints along the path
"""

import math


def circle_state(u, scale=80):
    """Circle geometry and derivatives at parameter `u`."""
    x = scale * math.cos(u)
    y = scale * math.sin(u)
    dx_du = -scale * math.sin(u)
    dy_du = scale * math.cos(u)
    ddx_du2 = -scale * math.cos(u)
    ddy_du2 = -scale * math.sin(u)
    return x, y, dx_du, dy_du, ddx_du2, ddy_du2


def circle(scale=80, num_points=200):
    """Circle of radius `scale`."""
    return [
        circle_state(2 * math.pi * i / num_points, scale=scale)[:2]
        for i in range(num_points)
    ]


def polygon(sides=3, scale=80, num_points=200):
    """Regular polygon with `sides` vertices.  `scale` = circumradius."""
    verts = [
        (scale * math.cos(2 * math.pi * i / sides - math.pi / 2),
         scale * math.sin(2 * math.pi * i / sides - math.pi / 2))
        for i in range(sides)
    ]
    verts.append(verts[0])  # close

    pts_per_seg = max(num_points // sides, 2)
    points = []
    for j in range(sides):
        x0, y0 = verts[j]
        x1, y1 = verts[j + 1]
        for k in range(pts_per_seg):
            t = k / pts_per_seg
            points.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return points


def heart_state(u, scale=80):
    """Heart geometry and derivatives at parameter `u`."""
    sin_u = math.sin(u)
    cos_u = math.cos(u)
    sin_2u = math.sin(2 * u)
    cos_2u = math.cos(2 * u)
    sin_3u = math.sin(3 * u)
    cos_3u = math.cos(3 * u)
    sin_4u = math.sin(4 * u)
    cos_4u = math.cos(4 * u)

    x = scale * sin_u ** 3
    y = -(scale / 17.0) * (13 * cos_u - 5 * cos_2u
                           - 2 * cos_3u - cos_4u)

    dx_du = 3.0 * scale * sin_u * sin_u * cos_u
    dy_du = (scale / 17.0) * (13 * sin_u - 10 * sin_2u
                              - 6 * sin_3u - 4 * sin_4u)

    ddx_du2 = 3.0 * scale * sin_u * (2.0 * cos_u * cos_u - sin_u * sin_u)
    ddy_du2 = (scale / 17.0) * (13 * cos_u - 20 * cos_2u
                                - 18 * cos_3u - 16 * cos_4u)
    return x, y, dx_du, dy_du, ddx_du2, ddy_du2


def heart(scale=80, num_points=200):
    """Heart shape.  `scale` controls overall size."""
    return [
        heart_state(2 * math.pi * i / num_points, scale=scale)[:2]
        for i in range(num_points)
    ]


def star_vertices(scale=80, arms=5):
    """Vertices for a star polygon."""
    inner = scale * 0.38
    verts = []
    for i in range(arms * 2):
        angle = math.pi * i / arms - math.pi / 2
        r = scale if i % 2 == 0 else inner
        verts.append((r * math.cos(angle), r * math.sin(angle)))
    return verts


def star(scale=80, num_points=200, arms=5):
    """Five-pointed star.  `scale` = outer radius."""
    verts = star_vertices(scale=scale, arms=arms)
    verts.append(verts[0])

    n_seg = len(verts) - 1
    pts_per_seg = max(num_points // n_seg, 2)
    points = []
    for j in range(n_seg):
        x0, y0 = verts[j]
        x1, y1 = verts[j + 1]
        for k in range(pts_per_seg):
            t = k / pts_per_seg
            points.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return points


def figure_eight_state(u, scale=70):
    """Figure-eight geometry and derivatives at parameter `u`."""
    sin_u = math.sin(u)
    cos_u = math.cos(u)
    x = scale * sin_u
    y = scale * sin_u * cos_u
    dx_du = scale * cos_u
    dy_du = scale * (cos_u * cos_u - sin_u * sin_u)
    ddx_du2 = -scale * sin_u
    ddy_du2 = -4.0 * scale * sin_u * cos_u
    return x, y, dx_du, dy_du, ddx_du2, ddy_du2


def figure_eight(scale=70, num_points=200):
    """Figure-eight (lemniscate).  `scale` = half-width."""
    return [
        figure_eight_state(2 * math.pi * i / num_points, scale=scale)[:2]
        for i in range(num_points)
    ]


# Registry — maps user-facing name → generator function
SHAPES = {
    "circle": circle,
    "heart": heart,
    "star": star,
    "figure_eight": figure_eight,
}

PARAMETRIC_SHAPES = {
    "heart": heart_state,
    "figure_eight": figure_eight_state,
}
