from datasets.waymo import WaymoDataset


def test_timestamps_from_end_backward_stride():
    ts = [100, 200, 300, 400, 500, 600]
    assert WaymoDataset._timestamps_from_end(
        ts, end_timestamp_micros=550, num_frames=3, stride=1
    ) == [300, 400, 500]
    assert WaymoDataset._timestamps_from_end(
        ts, end_timestamp_micros=600, num_frames=3, stride=2
    ) == [200, 400, 600]
    assert WaymoDataset._timestamps_from_end(
        ts, end_timestamp_micros=600, num_frames=10, stride=1
    ) == ts
    assert WaymoDataset._timestamps_from_end(
        ts, end_timestamp_micros=50, num_frames=3, stride=1
    ) == []