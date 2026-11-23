import importlib.util
import math
import unittest

from laser_turret.control import ControlMode, JointCommand
from laser_turret.simulation.mujoco_plant import MujocoPlant, default_model_path

MUJOCO_AVAILABLE = importlib.util.find_spec("mujoco") is not None


@unittest.skipUnless(MUJOCO_AVAILABLE, "MuJoCo is an optional simulation dependency")
class MujocoPlantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.plant = MujocoPlant()

    def command(
        self,
        mode: ControlMode,
        pan_rad: float = 0.0,
        tilt_rad: float = 0.0,
        *,
        expiry_s: float = 10.0,
    ) -> JointCommand:
        return JointCommand(1, self.plant.time_s, expiry_s, mode, pan_rad, tilt_rad)

    def test_model_has_two_hinges_and_two_position_actuators(self) -> None:
        mujoco = self.plant._mj
        self.assertTrue(default_model_path().is_file())
        self.assertEqual(self.plant.model.njnt, 2)
        self.assertEqual(self.plant.model.nu, 2)
        for name, actuator_name in (
            ("pan", "pan_servo_position"),
            ("tilt", "tilt_servo_position"),
        ):
            joint = self.plant.model.joint(name)
            actuator = self.plant.model.actuator(actuator_name)
            self.assertEqual(joint.type[0], mujoco.mjtJoint.mjJNT_HINGE)
            self.assertEqual(actuator.trnid[0], joint.id)
        for actual, expected in zip(
            self.plant.pan_limits_rad, (-math.pi / 2, math.pi / 2), strict=True
        ):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_joint_axes_parentage_and_positive_tilt_sign(self) -> None:
        self.assertEqual(list(self.plant.model.joint("pan").axis), [0.0, 0.0, -1.0])
        self.assertEqual(list(self.plant.model.joint("tilt").axis), [-1.0, 0.0, 0.0])
        self.assertEqual(self.plant.model.body("tilt").parentid[0], self.plant.model.body("pan").id)
        self.plant.reset(tilt_rad=math.radians(10))
        tilt_rotation = self.plant.data.body("tilt").xmat.reshape(3, 3)
        aim_world = tilt_rotation @ (0.0, -1.0, 0.0)
        self.assertGreater(aim_world[2], 0.0)

        self.plant.reset(pan_rad=math.radians(10))
        pan_rotation = self.plant.data.body("pan").xmat.reshape(3, 3)
        aim_world = pan_rotation @ (0.0, -1.0, 0.0)
        self.assertLess(aim_world[0], 0.0)

    def test_zero_pose_aims_along_negative_world_y(self) -> None:
        self.plant.reset()
        tilt_rotation = self.plant.data.body("tilt").xmat.reshape(3, 3)
        aim_world = tilt_rotation @ (0.0, -1.0, 0.0)
        self.assertAlmostEqual(aim_world[0], 0.0, places=6)
        self.assertAlmostEqual(aim_world[1], -1.0, places=6)
        self.assertAlmostEqual(aim_world[2], 0.0, places=6)
        for actual, expected in zip(
            self.plant.tilt_limits_rad, (-math.pi / 4, math.pi / 4), strict=True
        ):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_visual_target_uses_image_right_and_up_bearing_signs(self) -> None:
        origin = self.plant.data.site("camera_optical_center").xpos.copy()
        self.plant.set_visual_target_from_bearing(math.radians(20), math.radians(10))
        target = self.plant.data.body("visual_target").xpos
        self.assertLess(target[0], origin[0])
        self.assertLess(target[1], origin[1])
        self.assertGreater(target[2], origin[2])

    def test_active_position_commands_move_both_servo_joints(self) -> None:
        command = self.command(ControlMode.ACTIVE, math.radians(20), math.radians(8))
        state = self.plant.reset()
        for _ in range(200):
            state = self.plant.step(command, 0.005)
        self.assertGreater(state.pan_rad, math.radians(15))
        self.assertGreater(state.tilt_rad, math.radians(5))
        self.assertLessEqual(state.pan_rad, self.plant.pan_limits_rad[1])
        self.assertLessEqual(state.tilt_rad, self.plant.tilt_limits_rad[1])

    def test_disabled_mode_does_not_move_the_model(self) -> None:
        state = self.plant.reset(pan_rad=0.2, tilt_rad=-0.1)
        command = self.command(ControlMode.DISABLED, 1.0, 0.5)
        for _ in range(20):
            state = self.plant.step(command, 0.01)
        self.assertAlmostEqual(state.pan_rad, 0.2)
        self.assertAlmostEqual(state.tilt_rad, -0.1)
        self.assertEqual(state.applied_mode, ControlMode.DISABLED)

    def test_expired_command_enters_hold(self) -> None:
        command = self.command(ControlMode.ACTIVE, 0.5, 0.2, expiry_s=-1.0)
        state = self.plant.step(command, 0.01)
        self.assertEqual(state.applied_mode, ControlMode.HOLD)
        self.assertAlmostEqual(state.pan_rad, 0.0, places=4)
        self.assertLess(abs(state.tilt_rad), math.radians(0.01))

    def test_camera_is_fixed_while_head_site_moves(self) -> None:
        mujoco = self.plant._mj
        camera_site = mujoco.mj_name2id(
            self.plant.model, mujoco.mjtObj.mjOBJ_SITE, "camera_optical_center"
        )
        head_site = mujoco.mj_name2id(self.plant.model, mujoco.mjtObj.mjOBJ_SITE, "aim_origin")
        camera = self.plant.model.camera("base_camera")
        self.assertEqual(camera.bodyid[0], self.plant.model.body("base").id)
        camera_before = self.plant.data.site_xpos[camera_site].copy()
        head_before = self.plant.data.site_xpos[head_site].copy()
        command = self.command(ControlMode.ACTIVE, math.radians(30), math.radians(15))
        for _ in range(200):
            self.plant.step(command, 0.005)
        self.assertTrue((self.plant.data.site_xpos[camera_site] == camera_before).all())
        self.assertFalse((self.plant.data.site_xpos[head_site] == head_before).all())


if __name__ == "__main__":
    unittest.main()
