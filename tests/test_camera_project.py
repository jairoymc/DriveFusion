import numpy as np

from geometry.camera import box_edges_in_image, count_boxes_behind_ego, vehicle_points_to_uv


def test_vehicle_points_to_uv_forward():
    cal = {
        "width": 1920,
        "height": 1280,
        "intrinsic": {
            "f_u": 2000.0,
            "f_v": 2000.0,
            "c_u": 960.0,
            "c_v": 640.0,
        },
        "extrinsic_4x4": np.eye(4),
    }
    # Point 10 m in front of camera origin in vehicle = camera +x
    u, v, ok = vehicle_points_to_uv(np.array([[10.0, 0.0, 0.0]]), cal)
    assert ok[0]
    assert abs(u[0] - 960.0) < 1e-6
    assert abs(v[0] - 640.0) < 1e-6


def test_count_boxes_behind_ego():
    boxes = np.array([[5.0, 0, 0, 1, 1, 1, 0], [-1.0, 0, 0, 1, 1, 1, 0]])
    assert count_boxes_behind_ego(boxes) == 1


def test_box_edges_empty_behind_camera():
    cal = {
        "width": 100,
        "height": 100,
        "intrinsic": {"f_u": 500.0, "f_v": 500.0, "c_u": 50.0, "c_v": 50.0},
        "extrinsic_4x4": np.eye(4),
    }
    box = np.array([-5.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0])
    assert box_edges_in_image(box, cal) == []