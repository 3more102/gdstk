#!/usr/bin/env python

# Copyright 2020 Lucas Heitzmann Gabrielli.
# This file is part of gdstk, distributed under the terms of the
# Boost Software License - Version 1.0.  See the accompanying
# LICENSE file or <http://www.boost.org/LICENSE_1_0.txt>

from copy import deepcopy
import numpy
import gdstk

from conftest import assert_same_shape


def test_init():
    path = gdstk.FlexPath(0j, 2)
    assert path.layers == (0,)
    assert path.datatypes == (0,)
    assert path.num_paths == 1
    assert path.size == 1
    assert path.tolerance == 1e-2
    assert not path.simple_path
    assert path.scale_width
    assert path.joins == ("natural",)
    assert path.ends == ("flush",)
    assert path.bend_radius == (0,)
    assert path.bend_function == (None,)
    path.set_layers(1)
    path.set_datatypes(2)
    path.tolerance = 1e-3
    path.simple_path = True
    path.set_joins("round")
    path.set_ends((1, 2))
    path.set_bend_radius(0.1)
    path.set_bend_function(None)
    assert path.layers == (1,)
    assert path.datatypes == (2,)
    assert path.tolerance == 1e-3
    assert path.simple_path
    assert path.joins == ("round",)
    assert path.ends == ((1, 2),)
    assert path.bend_radius == (0.1,)
    assert path.bend_function == (None,)

    path = gdstk.FlexPath(0j, [2, 2], layer=3, datatype=[4, 5])
    assert path.layers == (3, 3)
    assert path.datatypes == (4, 5)
    assert path.num_paths == 2
    assert path.size == 1
    path.set_layers(5, 4)
    path.set_datatypes(3, 2)
    assert path.layers == (5, 4)
    assert path.datatypes == (3, 2)

    path = gdstk.FlexPath((0j, (1, 1)), 2, [-1, 1])
    assert path.layers == (0, 0)
    assert path.datatypes == (0, 0)
    assert path.num_paths == 2

    path = gdstk.FlexPath((1j, -1j), [2, 2], [-1, 1], layer=3, datatype=[4, 5])
    assert path.layers == (3, 3)
    assert path.datatypes == (4, 5)
    assert path.num_paths == 2
    assert path.bend_function == (None, None)
    dummy = lambda *args: (0j,)  # noqa E731
    path.set_bend_function(dummy, None)
    assert path.bend_function == (dummy, None)


def test_transforms(proof_cells):
    for scale_width in [True, False]:
        path0 = gdstk.FlexPath(
            (
                0j,
                1j,
                0.5 + 1j,
            ),
            [0.1, 0.2],
            0.3,
            tolerance=1e-4,
            scale_width=scale_width,
        )
        path0.turn(0.4, -numpy.pi, [0.2, 0.1]).segment((-0.2, 0), relative=True)
        paths = [
            path0,
            path0.copy().mirror((1.5, 0)),
            path0.copy().mirror((1.5, 0), (1.5, 1)),
            path0.copy().scale(2, (3, 0)),
            path0.copy().scale(-2, (-1, 0)),
            path0.copy().rotate(numpy.pi / 2, (2, 1)).translate(0.2, -0.3),
        ]
        assert_same_shape(proof_cells[f"FlexPath:scale_width_{scale_width}"].polygons, paths)


def test_points():
    path = gdstk.FlexPath((0j, 10j), 2).horizontal(10, 2, 1).vertical(0, 1, [1])
    numpy.testing.assert_array_equal(path.spine(), [[0, 0], [0, 10], [10, 10], [10, 0]])
    numpy.testing.assert_array_equal(path.widths(), [[2], [2], [2], [1]])
    numpy.testing.assert_array_equal(path.offsets(), [[0], [0], [0], [1]])
    path_spines = path.path_spines()
    assert len(path_spines) == 1
    numpy.testing.assert_array_equal(path_spines[0], [[0, 0], [0, 10], [10, 10], [11, 0]])

    path = gdstk.FlexPath((0j, 10j), [2, 2], 2).horizontal(10, 2, 1).vertical(0, 1, [-2, 1])
    numpy.testing.assert_array_equal(path.spine(), [[0, 0], [0, 10], [10, 10], [10, 0]])
    numpy.testing.assert_array_equal(path.widths(), [[2, 2], [2, 2], [2, 2], [1, 1]])
    numpy.testing.assert_array_equal(path.offsets(), [[-1, 1], [-1, 1], [-0.5, 0.5], [-2, 1]])
    path_spines = path.path_spines()
    assert len(path_spines) == 2


def test_path_ends(tmp_path):
    gdstk.Library().add(
        gdstk.Cell("Round").add(
            gdstk.FlexPath(2j, 0.5, ends="round", simple_path=True).turn(
                5, numpy.pi / 2, width=(0.5, "smooth")
            )
        ),
        gdstk.Cell("Flush").add(
            gdstk.FlexPath(3j, 0.5, ends="flush", simple_path=True).segment((3, 2))
        ),
        gdstk.Cell("Half-width").add(
            gdstk.FlexPath(4j, 0.1, ends="extended", simple_path=True).segment((1, 4))
        ),
        gdstk.Cell("Extended").add(
            gdstk.FlexPath(5j, 0.1, ends=(0.05, 0.1), simple_path=True).segment((1, 5))
        ),
    ).write_gds(tmp_path / "path_ends.gds")


def test_deepcopy():
    path = gdstk.FlexPath(0j, 2)
    path2 = deepcopy(path)

    assert path is not path2

    assert path.layers == path2.layers
    assert path.datatypes == path2.datatypes
    assert path.num_paths == path2.num_paths
    assert path.size == path2.size
    assert path.tolerance == path2.tolerance
    assert path.simple_path == path2.simple_path
    assert path.scale_width == path2.scale_width
    assert path.joins == path2.joins
    assert path.ends == path2.ends
    assert path.bend_radius == path2.bend_radius
    assert path.bend_function == path2.bend_function

    path2.set_layers(1)
    assert path.layers == (0,)
    assert path2.layers == (1,)


def test_raith_data():
    path = gdstk.FlexPath(0j, 2)
    raith_data = path.raith_data
    assert raith_data is not path.raith_data
    assert raith_data.base_cell_name is None

    path.raith_data = gdstk.RaithData("CELL", 1, 2, 3, 4, 5, 6, 7)
    assert path.raith_data.base_cell_name == "CELL"
    assert path.raith_data.dwelltime_selection == 1
    assert path.raith_data.pitch_parallel_to_path == 2
    assert path.raith_data.pitch_perpendicular_to_path == 3
    assert path.raith_data.pitch_scale == 4
    assert path.raith_data.periods == 5
    assert path.raith_data.grating_type == 6
    assert path.raith_data.dots_per_cycle == 7


def test_min_length():
    lib = gdstk.Library("test")
    tol = lib.precision / lib.unit

    path = gdstk.FlexPath(((0, 0), (tol, 0)), width=0.01, tolerance=tol)
    assert path.to_polygons()



def _tangent_racetrack(x, y, bend_radius):
    # Two quarter bends are tangent at the collinear side midpoint (#262).
    return gdstk.FlexPath(
        [(x, y), (x + 16.5, y), (x + 16.5, y + 15),
         (x + 16.5, y + 30), (x - 16.5, y + 30),
         (x - 16.5, y + 15), (x - 16.5, y), (x, y)],
        0.5, bend_radius=bend_radius,
    )


def test_tangent_bend_translation():
    reference = _tangent_racetrack(27.5, 0.7, 15)
    polygon = reference.to_polygons()[0]
    assert len(polygon.points) == 200
    for dx, dy in [(0, 100), (100, 100), (0, -100), (1000000, 1000000)]:
        path = _tangent_racetrack(27.5 + dx, 0.7 + dy, 15)
        result = path.to_polygons()[0]
        numpy.testing.assert_allclose(result.points - (dx, dy), polygon.points, rtol=0, atol=1e-8)
        numpy.testing.assert_allclose(result.area(), polygon.area(), rtol=0, atol=1e-7)


def test_tangent_bend_centerline_translation():
    center = _tangent_racetrack(27.5, 0.7, 15).path_spines()[0]
    assert len(center) == 102
    for dx, dy in [(0, 100), (100, 100), (0, -100), (1000000, 1000000)]:
        path = _tangent_racetrack(27.5 + dx, 0.7 + dy, 15)
        numpy.testing.assert_allclose(path.path_spines()[0] - (dx, dy), center, rtol=0, atol=1e-8)


def test_tangent_bend_gds_roundtrip(tmp_path):
    lib = gdstk.Library()
    for j in range(3):
        lib.new_cell("row%d" % j).add(_tangent_racetrack(27.5, 100 * j + 0.7, 15))
    filename = tmp_path / "tangent.gds"
    lib.write_gds(filename, max_points=10000)
    readback = gdstk.read_gds(filename)
    polygons = {cell.name: cell.polygons[0] for cell in readback.cells}
    for j in range(1, 3):
        result = polygons["row%d" % j]
        numpy.testing.assert_allclose(result.points - (0, j * 100), polygons["row0"].points, rtol=0, atol=1e-9)


def test_tangent_bend_room_controls():
    # Slightly smaller radius fits; a genuinely larger bend must still fall back.
    for radius, polygon_count, center_count in [(14.9, 200, 98), (15.000001, 28, 14), (15.1, 28, 14)]:
        reference = _tangent_racetrack(27.5, 0.7, radius)
        p0 = reference.to_polygons()[0]
        c0 = reference.path_spines()[0]
        assert len(p0.points) == polygon_count
        assert len(c0) == center_count
        for shift in (100, 1000000):
            path = _tangent_racetrack(27.5, shift + 0.7, radius)
            numpy.testing.assert_allclose(path.to_polygons()[0].points - (0, shift), p0.points, rtol=0, atol=1e-8)
            numpy.testing.assert_allclose(path.path_spines()[0] - (0, shift), c0, rtol=0, atol=1e-8)
