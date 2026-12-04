def boxes_in_path(boxes, width, height, trapezoid=None, *, box_format="xyxy"):
    """Return a list of bools indicating whether each box intersects a 4-point convex trapezoid.

    box_format: "xyxy" (default), "xyxyn", "xywhn", or "coco" (x, y, w, h).
    Trapezoid vertices are in image pixels (origin top-left), in perimeter order.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be > 0")
    if box_format not in ("xyxy", "xyxyn", "xywhn", "coco"):
        raise ValueError(f"invalid box_format: {box_format}")

    if trapezoid is None:
        trapezoid = [
            (0.4 * width, 0.8 * height),
            (0.6 * width, 0.8 * height),
            (width, height),
            (0, height),
        ]

    pts = list(trapezoid)
    if len(pts) != 4:
        raise ValueError("trapezoid needs 4 (x, y) points")

    # make sure the 4 points actually form a convex quad in order
    edges = []
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        edges.append((x2 - x1, y2 - y1))

    crosses = [
        edges[i][0] * edges[(i + 1) % 4][1] - edges[i][1] * edges[(i + 1) % 4][0]
        for i in range(4)
    ]
    if not (all(c > 0 for c in crosses) or all(c < 0 for c in crosses)):
        raise ValueError("trapezoid points must be convex and in perimeter order")

    # SAT: test box axes (x, y) + trapezoid edge normals
    axes = [(1, 0), (0, 1)] + [(-dy, dx) for dx, dy in edges]
    trap_bounds = []
    for ax, ay in axes:
        proj = [ax * x + ay * y for x, y in pts]
        trap_bounds.append((ax, ay, min(proj), max(proj)))

    results = []
    for box in boxes:
        a, b, c, d = [float(v) for v in box]
        if box_format == "xywhn":
            x1, x2 = (a - c / 2) * width, (a + c / 2) * width
            y1, y2 = (b - d / 2) * height, (b + d / 2) * height
        elif box_format == "coco":
            x1, y1, x2, y2 = a, b, a + c, b + d
        elif box_format == "xyxyn":
            x1, y1, x2, y2 = a * width, b * height, c * width, d * height
        else:  # xyxy
            x1, y1, x2, y2 = a, b, c, d

        if x2 < x1 or y2 < y1:
            raise ValueError(f"invalid box {box} for format '{box_format}'")

        corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        hit = True
        for ax, ay, lo, hi in trap_bounds:
            proj = [ax * x + ay * y for x, y in corners]
            if max(proj) < lo or min(proj) > hi:
                hit = False
                break
        results.append(hit)

    return results