from typing import Any


from torch.utils.data import Dataset
from geometry.lidar import range_image_to_vehicle_xyz, compensate_motion
import numpy as np
import torch
from datasets.waymo import LidarName, CameraName

class WaymoTorchDataset(Dataset):

    def __init__(
        self,
        dataset,
        segment_ids,
        lidar_names=(LidarName.TOP,),
        camera_names=(),
        sample_stride=1,
        transform=None,
    ):
        if not isinstance(sample_stride, int) or sample_stride < 1:
            raise ValueError("sample_stride must be a positive integer")

        if camera_names:
            raise NotImplementedError("Camera loading is not implemented yet")

        if not lidar_names:
            raise ValueError("At least one LiDAR must be selected")

        if isinstance(lidar_names, LidarName):
            lidar_names = (lidar_names,)

        self.lidar_names = tuple[LidarName, ...](lidar_names)
        self.camera_names = tuple[CameraName, ...](camera_names)
        self.segment_ids = tuple(segment_ids)

        self.dataset = dataset # WaymoDataset instance
        self.sample_stride = sample_stride # stride to sample frames from the segment
        self.transform = transform # transform to apply to the data

        # Build the index of (segment_id, timestamp) tuples for the dataset
        self.samples = self._build_index()

    def _build_index(self):
        """Build a list of (segment_id, timestamp) tuples for the dataset."""

        samples = []

        for segment_id in self.segment_ids:
            timestamps = self.dataset.get_timestamps(segment_id)

            for timestamp in timestamps[::self.sample_stride]:
                samples.append((segment_id, timestamp))

        return samples

    def _load_lidar(self, segment_id, timestamp, vehicle_pose, lidar_name):
        # 1. Convert range image to vehicle-frame point cloud (H, W = TOP range image)
        lidar_range_image = self.dataset.get_lidar_range_image(
            segment_id, timestamp, lidar=lidar_name
        )  # (H, W, 4)
        calibration = self.dataset.get_lidar_calibration(segment_id, lidar=lidar_name)
        points_xyz = range_image_to_vehicle_xyz(lidar_range_image, calibration)  # (H, W, 3)

        # 2. Extract valid points; N = number of returns
        valid_mask = lidar_range_image[..., 0] > 0  # (H, W)
        points_xyz = points_xyz[valid_mask]  # (N, 3)

        # 3. Apply motion compensation only for TOP lidar. Other lidars are already compensated.
        if lidar_name == LidarName.TOP:
            lidar_pose = self.dataset.get_lidar_pose_range_image(
                segment_id, timestamp, lidar=lidar_name
            )  # (H, W, 6)
            lidar_pose = lidar_pose[valid_mask]  # (N, 6)
            points_xyz = compensate_motion(points_xyz, lidar_pose, vehicle_pose)  # (N, 3)

        # 4. Construct XYZI point cloud
        intensity = lidar_range_image[..., 1][valid_mask]  # (N,)
        point_xyzi = np.concatenate([points_xyz, intensity[..., None]], axis=-1)  # (N, 4)
        point_xyzi = point_xyzi[np.isfinite(point_xyzi).all(axis=1)]  # (N, 4), ensure only valid points are returned
        return point_xyzi

    def _load_labels(self, segment_id, timestamp, vehicle_pose):
        # 1. Load 3D bounding boxes; M = number of GT objects
        labels_3d = self.dataset.get_3d_labels(segment_id, timestamp)
        boxes_3d = labels_3d["boxes"]  # (M, 7), vehicle-frame
        classes_3d = labels_3d["classes"]  # (M,)
        velocities_3d = labels_3d["velocities"]  # (M, 3), global ENU

        # 2. Convert velocities to vehicle-frame
        R = vehicle_pose[:3, :3]  # (3, 3)
        velocities_3d = velocities_3d @ R  # (M, 3)


        return {
            "boxes_3d": torch.as_tensor(
                boxes_3d, dtype=torch.float32
            ),
            "class_ids": torch.as_tensor(
                classes_3d, dtype=torch.long
            ),
            "velocities": torch.as_tensor(
                velocities_3d, dtype=torch.float32
            ),
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        segment_id, timestamp = self.samples[index]
        vehicle_pose = self.dataset.get_vehicle_pose(segment_id, timestamp)  # (4, 4)

        # 1. Initialize sample
        sample = {
            "segment_id": segment_id,
            "timestamp": timestamp,
            "vehicle_pose": torch.as_tensor(vehicle_pose, dtype=torch.float64),
        }

        # 2. Add lidar data
        if self.lidar_names:
            point_clouds = [self._load_lidar(segment_id, timestamp, vehicle_pose, lidar_name) for lidar_name in self.lidar_names]
            points = np.concatenate(point_clouds, axis=0)
            sample["points"] = torch.as_tensor(points, dtype=torch.float32)

        # 3. Add labels
        sample.update(self._load_labels(segment_id, timestamp, vehicle_pose))

        # 4. Apply transform
        if self.transform is not None:
            sample = self.transform(sample)

        return sample
