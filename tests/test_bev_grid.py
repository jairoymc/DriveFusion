import pytest

from geometry.bev_grid import BEVGridConfig


def test_default_grid_shape_and_dimensions():
    cfg = BEVGridConfig()
    assert cfg.width == 200
    assert cfg.height == 200
    assert cfg.shape == (200, 200)


def test_custom_grid_dimensions():
    cfg = BEVGridConfig(
        x_range=(-10.0, 80.0),
        y_range=(-10.0, 10.0),
        resolution=(0.25, 0.25),
    )
    assert cfg.width == 360
    assert cfg.height == 80
    assert cfg.shape == (80, 360)


def test_invalid_range_rejects_non_increasing_bounds():
    with pytest.raises(ValueError, match="Invalid range"):
        BEVGridConfig(x_range=(10.0, -10.0))


def test_invalid_resolution_non_positive():
    with pytest.raises(ValueError, match="Invalid resolution"):
        BEVGridConfig(resolution=(0.0, 0.5))
    with pytest.raises(ValueError, match="Invalid resolution"):
        BEVGridConfig(resolution=(0.5, -0.1))


def test_invalid_resolution_not_divisible_into_range():
    with pytest.raises(ValueError, match="Invalid resolution"):
        BEVGridConfig(x_range=(0.0, 10.0), resolution=(0.3, 0.5))


def test_frozen_config_is_immutable():
    cfg = BEVGridConfig()
    with pytest.raises(Exception):
        cfg.x_range = (-1.0, 1.0)  # type: ignore[misc]