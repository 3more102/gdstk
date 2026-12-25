#!/usr/bin/env python

import gdstk
import numpy
import pytest


@pytest.mark.parametrize("shape", ["rectangle", "polygon"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("offsets", [(1, 3, -2), (-3, -1), (3, 1, 2)])
def test_oas_explicit_axis_repetition_geometry(tmp_path, axis, offsets, shape):
    lib = gdstk.Library()
    cell = lib.new_cell("Base")
    if shape == "rectangle":
        polygon = gdstk.rectangle((0, 0), (1, 1))
        expected_area = 1.0
    else:
        polygon = gdstk.Polygon([(0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)])
        expected_area = 0.75
    keyword = "x_offsets" if axis == 0 else "y_offsets"
    polygon.repetition = gdstk.Repetition(**{keyword: offsets})
    cell.add(polygon)
    expected = []
    for offset in (0, *offsets):
        lower = [0, 0]
        lower[axis] = offset
        expected.append((*lower, lower[0] + 1, lower[1] + 1))

    def boxes(layout):
        polygons = layout["Base"].get_polygons()
        assert len(polygons) == len(expected)
        for p in polygons:
            assert p.area() == pytest.approx(expected_area)
        return sorted(tuple(numpy.asarray(p.bounding_box()).ravel()) for p in polygons)

    path_gds = tmp_path / "repetition.gds"
    path_oas = tmp_path / "repetition.oas"
    lib.write_gds(path_gds)
    lib.write_oas(path_oas)
    # GDSII writes the same copies explicitly; neither the in-memory layout
    # nor the writer's choice of OASIS repetition encoding is an oracle.
    numpy.testing.assert_allclose(boxes(gdstk.read_gds(path_gds)), sorted(expected), rtol=0, atol=1e-12)
    numpy.testing.assert_allclose(boxes(gdstk.read_oas(path_oas)), sorted(expected), rtol=0, atol=1e-12)
    numpy.testing.assert_allclose(boxes(lib), sorted(expected), rtol=0, atol=1e-12)
