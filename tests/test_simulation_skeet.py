import importlib.util
import math
import unittest

NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None

if NUMPY_AVAILABLE:
    import numpy as np

    from laser_turret.simulation.skeet import (
        PositionVelocityKalman3D,
        SensorConfig,
        SkeetSensor,
        SkeetWorldConfig,
        TargetTrajectory,
        aim_direction,
        angular_radius_deg,
        bearing_of,
        predict_point,
        ray_distance,
        resolve_beam,
        sample_trajectory,
        spherical_covariance,
        wrap_angle,
    )


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is an optional dependency")
class GeometryTests(unittest.TestCase):
    def test_bearing_and_aim_direction_round_trip(self) -> None:
        for pan, tilt in [(0.0, 0.0), (0.4, -0.2), (-1.2, 0.6)]:
            direction = aim_direction(pan, tilt)
            self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0)
            recovered = bearing_of(3.0 * direction)
            self.assertAlmostEqual(recovered[0], pan)
            self.assertAlmostEqual(recovered[1], tilt)

    def test_positive_pan_is_right_and_positive_tilt_is_up(self) -> None:
        self.assertGreater(bearing_of(np.array([3.0, 1.0, 0.0]))[0], 0.0)
        self.assertGreater(bearing_of(np.array([3.0, 0.0, 1.0]))[1], 0.0)

    def test_wrap_angle_stays_in_half_open_interval(self) -> None:
        self.assertAlmostEqual(wrap_angle(3.0 * math.pi / 2.0), -math.pi / 2.0)
        self.assertAlmostEqual(wrap_angle(-3.0 * math.pi / 2.0), math.pi / 2.0)
        self.assertAlmostEqual(wrap_angle(0.25), 0.25)

    def test_angular_radius_and_prediction(self) -> None:
        self.assertAlmostEqual(
            angular_radius_deg(0.04, np.array([4.0, 0.0, 0.0])), math.degrees(math.atan(0.01))
        )
        np.testing.assert_allclose(
            predict_point(np.zeros(3), np.array([1.0, 0.0, 4.0]), np.array([0.0, 0.0, -10.0]), 0.2),
            [0.2, 0.0, 0.8 - 0.2],
        )


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is an optional dependency")
class BeamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.toss = TargetTrajectory(
            np.array([4.0, 0.5, 0.0]), np.array([0.0, 0.5, 4.0]), np.array([0.0, 0.0, -9.81])
        )

    def test_ray_distance_is_perpendicular_in_front_and_radial_behind(self) -> None:
        direction = np.array([1.0, 0.0, 0.0])
        points = np.array([[3.0, 0.4, 0.0], [-2.0, 0.0, 0.0]])
        np.testing.assert_allclose(ray_distance(points, direction), [0.4, 2.0])

    def test_beam_on_the_object_now_hits_instantly(self) -> None:
        pan, tilt = bearing_of(self.toss.position(0.2))
        result = resolve_beam(self.toss, 0.2, pan, tilt, 0.04, 0.05)
        self.assertTrue(result.hit)
        self.assertAlmostEqual(result.time_offset_s, 0.0)
        self.assertLess(result.miss_distance_m, 1e-9)

    def test_a_pulse_hits_when_the_object_moves_through_the_beam(self) -> None:
        # Aim where the object will be 30 ms after the pulse starts.
        pan, tilt = bearing_of(self.toss.position(0.23))
        late = resolve_beam(self.toss, 0.2, pan, tilt, 0.04, 0.05)
        self.assertTrue(late.hit)
        self.assertAlmostEqual(late.time_offset_s, 0.03, delta=0.003)
        too_short = resolve_beam(self.toss, 0.2, pan, tilt, 0.04, 0.004)
        self.assertFalse(too_short.hit)

    def test_one_degree_off_misses_an_apple_at_four_metres(self) -> None:
        pan, tilt = bearing_of(self.toss.position(0.2))
        miss = resolve_beam(self.toss, 0.2, pan + math.radians(1.0), tilt, 0.04, 0.001)
        self.assertFalse(miss.hit)
        self.assertGreater(miss.miss_distance_m, 0.06)


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is an optional dependency")
class LaunchTests(unittest.TestCase):
    def test_tosses_are_seeded_and_inside_configured_ranges(self) -> None:
        config = SkeetWorldConfig()
        launch = config.launch
        first = sample_trajectory(np.random.default_rng(4), config)
        again = sample_trajectory(np.random.default_rng(4), config)
        np.testing.assert_array_equal(first.position0, again.position0)
        np.testing.assert_array_equal(first.velocity0, again.velocity0)
        for seed in range(50):
            toss = sample_trajectory(np.random.default_rng(seed), config)
            horizontal = math.hypot(toss.position0[0], toss.position0[1])
            pan, _ = bearing_of(toss.position0)
            self.assertTrue(launch.range_m[0] <= horizontal <= launch.range_m[1])
            self.assertTrue(launch.azimuth_rad[0] <= pan <= launch.azimuth_rad[1])
            low, high = launch.release_height_m
            self.assertTrue(low <= toss.position0[2] <= high)
            self.assertTrue(launch.vertical_speed_mps[0] <= toss.velocity0[2])
            np.testing.assert_allclose(toss.acceleration, config.gravity_vector)

    def test_world_config_validates_inputs(self) -> None:
        with self.assertRaises(ValueError):
            SkeetWorldConfig(hit_radius_m=0.0)
        with self.assertRaises(ValueError):
            SkeetWorldConfig(pulse_s=0.2)  # longer than the Pico's 100 ms cap
        with self.assertRaises(ValueError):
            SkeetWorldConfig(sensor=SensorConfig(mount="drone"))
        with self.assertRaises(ValueError):
            SkeetWorldConfig(sensor=SensorConfig(confidence_smoothing=0.0))
        with self.assertRaises(ValueError):
            SkeetWorldConfig(sensor=SensorConfig(latency_s=-0.1))
        np.testing.assert_allclose(
            SkeetWorldConfig(model_gravity=False).modelled_acceleration, np.zeros(3)
        )


@unittest.skipUnless(NUMPY_AVAILABLE, "numpy is an optional dependency")
class SensorAndKalmanTests(unittest.TestCase):
    def test_fixed_camera_ignores_turret_aim_but_turret_camera_follows_it(self) -> None:
        ahead = np.array([5.0, 0.0, 0.5])
        fixed = SkeetSensor(SensorConfig(detection_probability=1.0), np.random.default_rng(0))
        self.assertIsNotNone(fixed.observe(ahead, 1.0, 0.4))
        self.assertIsNone(fixed.observe(np.array([5.0, 5.0, 0.0]), 0.8, 0.0))
        mounted = SkeetSensor(
            SensorConfig(mount="turret", detection_probability=1.0), np.random.default_rng(0)
        )
        self.assertIsNotNone(mounted.observe(ahead, 0.0, 0.1))
        self.assertIsNone(mounted.observe(ahead, 1.0, 0.0))
        self.assertIsNotNone(mounted.observe(ahead, 1.0, 0.0, force=True))

    def test_noise_free_sensor_is_exact_and_missed_detections_return_none(self) -> None:
        exact = SensorConfig(
            bearing_noise_rad=0.0, range_noise_fraction=0.0, detection_probability=1.0
        )
        point = np.array([4.0, 1.0, 0.5])
        measurement = SkeetSensor(exact, np.random.default_rng(0)).observe(point, 0.0, 0.0)
        assert measurement is not None
        np.testing.assert_allclose(measurement.position, point)
        np.testing.assert_allclose(spherical_covariance(point, exact), np.zeros((3, 3)), atol=1e-15)
        blind = SkeetSensor(SensorConfig(detection_probability=0.0), np.random.default_rng(0))
        self.assertIsNone(blind.observe(point, 0.0, 0.0))

    def test_spherical_covariance_is_symmetric_positive_definite(self) -> None:
        covariance = spherical_covariance(np.array([5.0, 2.0, 1.0]), SensorConfig())
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-15)
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0.0))

    def test_kalman_with_gravity_input_tracks_a_toss(self) -> None:
        config = SensorConfig(detection_probability=1.0)
        sensor = SkeetSensor(config, np.random.default_rng(7))
        toss = TargetTrajectory(
            np.array([3.5, -0.3, 0.0]), np.array([0.2, 0.8, 4.0]), np.array([0.0, 0.0, -9.81])
        )
        first = sensor.observe(toss.position(0.0), 0.0, 0.0, force=True)
        assert first is not None
        kalman = PositionVelocityKalman3D(
            first.position,
            first.covariance,
            acceleration=toss.acceleration,
            accel_std_mps2=2.0,
            initial_velocity_std_mps=3.0,
        )
        dt = 1.0 / 30.0
        for step in range(1, 21):
            kalman.predict(dt)
            measurement = sensor.observe(toss.position(step * dt), 0.0, 0.0, force=True)
            assert measurement is not None
            kalman.update(measurement.position, measurement.covariance)
        now = 20 * dt
        self.assertLess(float(np.linalg.norm(kalman.velocity - toss.velocity(now))), 0.8)
        ahead = kalman.predicted_point(0.066)
        self.assertLess(float(np.linalg.norm(ahead - toss.position(now + 0.066))), 0.1)
        np.testing.assert_allclose(kalman.covariance, kalman.covariance.T, atol=1e-12)
        np.testing.assert_allclose(
            kalman.predicted_position_covariance(0.0), kalman.covariance[:3, :3]
        )


if __name__ == "__main__":
    unittest.main()
