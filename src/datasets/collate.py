import torch


def collate_fn(samples):
    """
    Collate individual Waymo samples into a batch.

    segment_ids: List[str] dtype=str
    timestamps: List[int] dtype=torch.long
    vehicle_poses: List[torch.Tensor] dtype=torch.float64
    boxes_3d: List[torch.Tensor] dtype=torch.float32
    class_ids: List[int] dtype=torch.long
    velocities: List[torch.Tensor] dtype=torch.float32
    points: List[torch.Tensor] dtype=torch.float32

    """

    batch = {
        "batch_size": len(samples),

        # Metadata
        "segment_id": [
            s["segment_id"] for s in samples
        ],
        "timestamp": torch.as_tensor(
            [s["timestamp"] for s in samples],
            dtype=torch.long,
        ),

        # Fixed-size tensors
        "vehicle_pose": torch.stack(
            [s["vehicle_pose"] for s in samples],
            dim=0,
        ),

        # Variable-size labels
        "boxes_3d": [
            s["boxes_3d"] for s in samples
        ],
        "class_ids": [
            s["class_ids"] for s in samples
        ],
        "velocities": [
            s["velocities"] for s in samples
        ],
    }

    # Variable-size LiDAR point clouds
    if "points" in samples[0]:
        batch["points"] = [
            s["points"] for s in samples
        ]

    return batch