import numpy as np

from geometry.boxes import iter_box_edges, waymo_box_vertices


def test_waymo_box_vertices_axis_aligned():
    # center (1,2,3), size 4×6×2, heading 0
    box = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 2.0, 0.0])
    v = waymo_box_vertices(box)
    assert v.shape == (8, 3)
    assert np.allclose(v.min(axis=0), [-1.0, -1.0, 2.0])
    assert np.allclose(v.max(axis=0), [3.0, 5.0, 4.0])


def test_iter_box_edges_single_and_batch():
    boxes = np.array(
        [
            [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0],
            [5.0, 0.0, 0.0, 1.0, 1.0, 1.0, np.pi / 2],
        ]
    )
    assert len(list(iter_box_edges(boxes[0]))) == 12
    assert len(list(iter_box_edges(boxes))) == 24