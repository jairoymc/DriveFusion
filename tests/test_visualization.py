import matplotlib

matplotlib.use("Agg")

import numpy as np

from visualization.camera import draw_xyxy_boxes
from visualization.lidar import plot_bev_lidar_frame, plot_gt_lidar_3d_and_bev, plot_range_depth


class _FakeDataset:
    def get_lidar_range_image(self, segment_id, timestamp, lidar=None):
        h, w = 4, 8
        depth = np.full((h, w), 10.0, dtype=np.float32)
        return np.stack([depth, np.zeros((h, w), np.float32)], axis=-1)

    def get_lidar_calibration(self, segment_id, lidar=None):
        return {"extrinsic": np.eye(4, dtype=np.float32)}

    def get_lidar_pose_range_image(self, segment_id, timestamp, lidar=None):
        return np.tile(np.eye(4, dtype=np.float32), (4, 8, 1, 1))

    def get_vehicle_pose(self, segment_id, timestamp):
        return np.eye(4, dtype=np.float32)

    def get_3d_labels(self, segment_id, timestamp):
        box = np.array([5.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0])
        return {
            "boxes": box[np.newaxis, :],
            "classes": np.array([1], dtype=np.int8),
            "object_ids": ["obj0"],
            "velocities": np.zeros((1, 3), dtype=np.float64),
        }


def test_draw_xyxy_boxes_smoke():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    draw_xyxy_boxes(ax, np.array([[1, 2, 3, 4]]))
    plt.close(fig)


def test_plot_range_depth_smoke():
    ri = np.full((2, 3, 2), 5.0, dtype=np.float32)
    fig = plot_range_depth(ri)
    assert fig.axes
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_plot_gt_lidar_3d_and_bev_smoke(monkeypatch):
    import visualization.lidar as viz_lidar

    def _fast_xyz(range_image, calibration):
        pts = np.zeros((*range_image.shape[:2], 3), dtype=np.float64)
        pts[..., 0] = range_image[..., 0]
        return pts

    monkeypatch.setattr(viz_lidar, "range_image_to_vehicle_xyz", _fast_xyz)
    monkeypatch.setattr(viz_lidar, "compensate_motion", lambda pts, *_: pts)

    fig = plot_gt_lidar_3d_and_bev(
        _FakeDataset(), "seg", 0, point_stride_3d=1, point_stride_bev=1
    )
    import matplotlib.pyplot as plt

    assert len(fig.axes) == 2
    plt.close(fig)


def test_plot_bev_smoke(monkeypatch):
    import visualization.lidar as viz_lidar

    monkeypatch.setattr(
        viz_lidar,
        "range_image_to_vehicle_xyz",
        lambda ri, cal: np.stack([ri[..., 0], np.zeros_like(ri[..., 0]), np.zeros_like(ri[..., 0])], axis=-1),
    )
    monkeypatch.setattr(viz_lidar, "compensate_motion", lambda pts, *_: pts)

    fig = plot_bev_lidar_frame(_FakeDataset(), "seg", 0, point_stride=1)
    import matplotlib.pyplot as plt

    plt.close(fig)