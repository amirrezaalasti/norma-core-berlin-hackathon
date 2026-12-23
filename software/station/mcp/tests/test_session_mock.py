"""Integration tests for StationSession's control-flow logic against fake_station's
in-process fake -- no real Station daemon or motors needed. Complements
test_kinematics.py (pure IK/FK math) by covering the session/protobuf/command layer.
"""

from __future__ import annotations

import asyncio

import pytest

from norma_station_mcp import fake_station, kinematics
from norma_station_mcp import session as session_mod

ARM_JOINT_IDS = tuple(range(1, 8))
GRIPPER_ID = fake_station.GRIPPER_MOTOR_ID


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(session_mod, "new_station_client", fake_station.new_station_client)
    monkeypatch.setattr(session_mod, "send_commands", fake_station.send_commands)
    return session_mod.StationSession(host="fake")


def test_connection_status(session):
    async def body():
        await session.wait_for_inference()
        info = session.connection_info()
        assert info["connected"] is True
        assert info["setup_done"] is True
        assert info["has_latest_inference"] is True

    run(body())


def test_get_arm_state_detects_elrobot(session):
    async def body():
        await session.wait_for_inference()
        state = session.get_arm_state()
        assert state["arm_type"] == "elrobot"
        assert len(state["joints"]) == 7
        assert state["gripper"]["motor_id"] == GRIPPER_ID
        assert all(j["torque_enabled"] is False for j in state["joints"])

    run(body())


def test_get_arm_state_home_pose(session):
    async def body():
        await session.wait_for_inference()
        state = session.get_arm_state()
        for joint in state["joints"]:
            motor_id = joint["motor_id"]
            expected = kinematics.radians_to_normalized(kinematics.HOME_JOINT_RAD[motor_id], motor_id)
            assert joint["present_position_normalized"] == pytest.approx(expected, abs=1e-3)

    run(body())


def test_get_arm_state_flags_out_of_calibrated_range(session):
    async def body():
        await session.wait_for_inference()
        # Force motor 5 outside its calibrated range directly in the fake bus state --
        # simulates a motor that's drifted past a soft limit under load (the real
        # incident this guards against), not a value sent via a normal command.
        motor = session.client.bus.motors[5]
        motor.present_position = motor.range_min - 50
        session.client.push_frame_now()
        await asyncio.sleep(0)

        state = session.get_arm_state()
        joint5 = next(j for j in state["joints"] if j["motor_id"] == 5)
        assert joint5["out_of_calibrated_range"] is True
        assert joint5["present_position_normalized"] < 0.0

    run(body())


def test_get_gripper_xyz_refuses_cleanly_on_out_of_range_motor(session):
    async def body():
        await session.wait_for_inference()
        motor = session.client.bus.motors[5]
        motor.present_position = motor.range_min - 50
        session.client.push_frame_now()
        await asyncio.sleep(0)

        with pytest.raises(RuntimeError, match="outside its calibrated"):
            await session.get_gripper_xyz()

    run(body())


def test_move_arm_pose_refuses_cleanly_when_other_joint_out_of_range(session):
    async def body():
        await session.wait_for_inference()
        motor = session.client.bus.motors[5]
        motor.present_position = motor.range_min - 50
        session.client.push_frame_now()
        await asyncio.sleep(0)

        # Moving joint 4 still needs joint 5's *current* position for the workspace
        # floor's FK check (joint 5 isn't part of this move's proposed positions) --
        # must refuse cleanly rather than raising the raw ValueError from
        # kinematics.normalized_to_radians.
        with pytest.raises(RuntimeError, match="outside its calibrated"):
            await session.move_arm_pose({4: 0.5})

    run(body())


def test_open_close_gripper(session):
    async def body():
        await session.wait_for_inference()
        await session.open_gripper()
        motor = session.get_motor("auto", GRIPPER_ID)
        assert motor["present_position"] == motor["range_min"]

        await session.close_gripper()
        motor = session.get_motor("auto", GRIPPER_ID)
        assert motor["present_position"] == motor["range_max"]

    run(body())


def test_set_gripper_partial(session):
    async def body():
        await session.wait_for_inference()
        result = await session.set_gripper(0.5)
        assert result["gripper_state"] == "partial"
        motor = session.get_motor("auto", GRIPPER_ID)
        assert motor["present_position"] == motor["range_min"] + 0.5 * (motor["range_max"] - motor["range_min"])

    run(body())


def test_move_joint_single(session):
    async def body():
        await session.wait_for_inference()
        # joint 4 @ 0.45 (others at home) -- forward_kinematics gives z~=+0.046, above
        # MIN_SAFE_Z_M, without touching joint 3 (which has its own, tighter floor --
        # see JOINT_SAFE_MIN_NORMALIZED). Joints 1/2/5 barely affect z from home, so a
        # single-joint test using any of those would trip the workspace floor instead.
        await session.move_joint(4, 0.45)
        motor = session.get_motor("auto", 4)
        assert motor["present_position"] == motor["range_min"] + 0.45 * (motor["range_max"] - motor["range_min"])

    run(body())


def test_move_joint_rejects_below_safety_floor(session):
    async def body():
        await session.wait_for_inference()
        before = session.get_motor("auto", 2)["present_position"]

        # joint 2 @ 0.5 (others at home) -- forward_kinematics gives z~=-0.147, below
        # MIN_SAFE_Z_M. This is the exact configuration that motivated extending the
        # workspace floor check to joint-space moves: a real demo motion ("nod") used
        # to jump straight to this value and visibly drove the gripper toward the
        # table, with no protection at all since the floor only covered move_to_xyz.
        with pytest.raises(RuntimeError, match="workspace safety floor"):
            await session.move_joint(2, 0.5)

        after = session.get_motor("auto", 2)["present_position"]
        assert after == before

    run(body())


def test_move_joint_rejects_below_joint_safe_min(session):
    async def body():
        await session.wait_for_inference()
        before = session.get_motor("auto", 3)["present_position"]

        # Motor 3 specifically -- see JOINT_SAFE_MIN_NORMALIZED in session.py for why
        # this motor (and only this one) has a measured-safe floor tighter than its
        # full calibrated range.
        with pytest.raises(RuntimeError, match="measured-safe minimum"):
            await session.move_joint(3, 0.5)

        after = session.get_motor("auto", 3)["present_position"]
        assert after == before

    run(body())


def test_move_joint_gripper_only_skips_floor_check(session):
    async def body():
        await session.wait_for_inference()
        # Gripper isn't part of the IK chain -- moving it must never be blocked by the
        # workspace floor check, regardless of value.
        await session.set_gripper(0.5)
        assert session.get_motor("auto", fake_station.GRIPPER_MOTOR_ID)["present_position"] > 0

    run(body())


def test_move_arm_pose_multi(session):
    async def body():
        await session.wait_for_inference()
        before_motor2 = session.get_motor("auto", 2)["present_position"]

        # 1=0.3, 4=0.45 chosen via forward_kinematics to stay above MIN_SAFE_Z_M --
        # joint 4 is what raises z here; joint 1 barely affects it. Avoids joint 3
        # entirely, which has its own, tighter floor (JOINT_SAFE_MIN_NORMALIZED).
        await session.move_arm_pose({1: 0.3, 4: 0.45})

        motor1 = session.get_motor("auto", 1)
        motor4 = session.get_motor("auto", 4)
        motor2 = session.get_motor("auto", 2)
        assert motor1["present_position"] == motor1["range_min"] + 0.3 * (motor1["range_max"] - motor1["range_min"])
        assert motor4["present_position"] == motor4["range_min"] + 0.45 * (motor4["range_max"] - motor4["range_min"])
        assert motor2["present_position"] == before_motor2

    run(body())


def test_enable_disable_arm_torque(session):
    async def body():
        await session.wait_for_inference()
        await session.enable_arm_torque()
        for motor_id in (*ARM_JOINT_IDS, GRIPPER_ID):
            assert session.get_motor("auto", motor_id)["torque_enabled"] is True

        await session.disable_arm_torque()
        for motor_id in (*ARM_JOINT_IDS, GRIPPER_ID):
            assert session.get_motor("auto", motor_id)["torque_enabled"] is False

    run(body())


def test_get_gripper_xyz_at_home(session):
    async def body():
        await session.wait_for_inference()
        result = await session.get_gripper_xyz()
        # Tolerance is looser than kinematics.IK_POSITION_TOLERANCE_M -- seeding round-trips
        # HOME_JOINT_RAD through integer step quantization (normalized_to_steps truncates),
        # which introduces a small reconstruction error this test must absorb.
        for actual, expected in zip(result["xyz"], kinematics.HOME_POSE_XYZ):
            assert actual == pytest.approx(expected, abs=0.01)

    run(body())


def _small_nudge_target() -> list[float]:
    # A direct Cartesian offset rather than a joint perturbation: joints 1/2/5 barely
    # move z from home (stays within ~1cm of 0, i.e. right at/below MIN_SAFE_Z_M in this
    # idealized/no-settling-bias fake backend -- see that constant's docstring), so any
    # nudge needs to deliberately lift z to clear the workspace floor. This specific
    # small lift was verified via solve_ik to also keep joint 3 above
    # JOINT_SAFE_MIN_NORMALIZED and every joint's seed-to-solution delta under
    # TESTING_MAX_JOINT_DELTA_RAD -- other nearby-seeming targets (e.g. adding any y
    # offset) trip one or the other.
    return [0.0, 0.0, 0.013]


def _far_target() -> list[float]:
    return list(kinematics.forward_kinematics({i: 0.0 for i in range(1, 8)}))


def test_move_to_xyz_small_delta(session):
    async def body():
        await session.wait_for_inference()
        target = _small_nudge_target()
        await session.move_to_xyz(target)
        result = await session.get_gripper_xyz()
        for actual, expected in zip(result["xyz"], target):
            assert actual == pytest.approx(expected, abs=0.01)

    run(body())


def test_move_to_xyz_seeds_ik_from_current_pose_for_continuity(session):
    async def body():
        await session.wait_for_inference()
        before = (await session.get_gripper_xyz())["joint_rad"]

        # A small +Z-only move from home has no reason to touch joint 7 (wrist roll) --
        # it's redundant for this target. Without seeding solve_ik from the arm's
        # current pose, the optimizer converges to an arbitrary point in that redundant
        # null space each call (always starting from all-zero), so joint 7 could land
        # anywhere; seeded from "where the arm already is," it should stay put instead.
        # Same target as _small_nudge_target() -- verified to also keep joint 3 above
        # JOINT_SAFE_MIN_NORMALIZED; a bigger lift (e.g. the original 0.04) solves to
        # joint 3 dropping below that floor in this idealized backend.
        await session.move_to_xyz([0.0, 0.0, 0.013])

        after = (await session.get_gripper_xyz())["joint_rad"]
        assert after[7] == pytest.approx(before[7], abs=0.01)

    run(body())


def test_move_to_xyz_rejects_large_delta(session):
    async def body():
        await session.wait_for_inference()
        before = await session.get_gripper_xyz()
        with pytest.raises(RuntimeError, match="Refusing move"):
            await session.move_to_xyz(_far_target())
        after = await session.get_gripper_xyz()
        assert after["joint_rad"] == before["joint_rad"]

    run(body())


def test_move_to_xyz_rejects_large_joint_delta(session, monkeypatch):
    async def body():
        await session.wait_for_inference()
        before = await session.get_gripper_xyz()

        # Force solve_ik to return a solution where one joint jumps far from the seed --
        # simulates the singularity/branch-jump failure mode TESTING_MAX_JOINT_DELTA_RAD
        # exists to catch (hit on real hardware, see session.py), without needing a real
        # target that happens to trigger it.
        real_solve_ik = kinematics.solve_ik

        def fake_solve_ik(target, *, initial_joint_rad=None, **kwargs):
            solution = dict(real_solve_ik(target, initial_joint_rad=initial_joint_rad, **kwargs))
            solution[5] += 10 * session_mod.TESTING_MAX_JOINT_DELTA_RAD
            return solution

        monkeypatch.setattr(session_mod.kinematics, "solve_ik", fake_solve_ik)

        with pytest.raises(RuntimeError, match="per-joint safety cap"):
            await session.move_to_xyz(_small_nudge_target())

        after = await session.get_gripper_xyz()
        assert after["joint_rad"] == before["joint_rad"]

    run(body())


def test_move_to_xyz_rejects_below_safety_floor(session):
    async def body():
        await session.wait_for_inference()
        before = await session.get_gripper_xyz()
        below_floor = [0.0, 0.0, session_mod.MIN_SAFE_Z_M - 0.05]
        with pytest.raises(RuntimeError, match="workspace safety floor"):
            await session.move_to_xyz(below_floor)
        after = await session.get_gripper_xyz()
        assert after["joint_rad"] == before["joint_rad"]

    run(body())


def test_go_home_from_offset(session):
    async def body():
        await session.wait_for_inference()
        await session.move_to_xyz(_small_nudge_target())

        await session.go_home()
        result = await session.get_gripper_xyz()
        for actual, expected in zip(result["xyz"], kinematics.HOME_POSE_XYZ):
            assert actual == pytest.approx(expected, abs=0.01)

    run(body())


def _second_small_nudge_target() -> list[float]:
    """A second point distinct from _small_nudge_target(), close enough to stay within
    TESTING_MAX_MOVE_DELTA_M of it for waypoint-sequence tests. Also verified via
    solve_ik (seeded from _small_nudge_target()'s solution) to clear every safety check
    -- see that function's docstring."""
    return [0.0, 0.0, 0.02]


def test_move_through_waypoints_sequence(session):
    async def body():
        await session.wait_for_inference()
        wp1 = _small_nudge_target()
        wp2 = _second_small_nudge_target()

        result = await session.move_through_waypoints([wp1, wp2])
        assert result["waypoint_count"] == 2
        assert [step["index"] for step in result["steps"]] == [0, 1]

        final = await session.get_gripper_xyz()
        for actual, expected in zip(final["xyz"], wp2):
            assert actual == pytest.approx(expected, abs=0.01)

    run(body())


def test_move_through_waypoints_stops_on_failure(session):
    async def body():
        await session.wait_for_inference()
        wp1 = _small_nudge_target()

        with pytest.raises(RuntimeError, match="Refusing move"):
            await session.move_through_waypoints([wp1, _far_target()])

        after = await session.get_gripper_xyz()
        for actual, expected in zip(after["xyz"], wp1):
            assert actual == pytest.approx(expected, abs=0.01)

    run(body())


def test_pick_at_xyz_sequential_consistency(session):
    async def body():
        await session.wait_for_inference()
        target = _small_nudge_target()
        # A smaller approach_height_m than the default -- the "approach" step (target z
        # + approach_height_m) needs extra lift on top of the nudge target itself, and
        # in this idealized fake backend that solves to joint 3 dropping below
        # JOINT_SAFE_MIN_NORMALIZED for anything much bigger than this. Verified via the
        # real pick_at_xyz call, not hand-derived -- this region is seed-sensitive
        # enough that small floating-point differences in the IK seed change the result.
        result = await session.pick_at_xyz(target, approach_height_m=0.003)
        assert [step["step"] for step in result["steps"]] == [
            "open_gripper",
            "approach",
            "descend",
            "close_gripper",
            "retreat",
        ]
        gripper = session.get_motor("auto", GRIPPER_ID)
        assert gripper["present_position"] == gripper["range_max"]

    run(body())


def test_place_at_xyz_sequential_consistency(session):
    async def body():
        await session.wait_for_inference()
        target = _small_nudge_target()
        # See test_pick_at_xyz_sequential_consistency -- same reasoning for the smaller
        # approach_height_m.
        result = await session.place_at_xyz(target, approach_height_m=0.003)
        assert [step["step"] for step in result["steps"]] == [
            "approach",
            "descend",
            "open_gripper",
            "retreat",
        ]
        gripper = session.get_motor("auto", GRIPPER_ID)
        assert gripper["present_position"] == gripper["range_min"]

    run(body())


def test_move_motor_steps_single_write(session):
    async def body():
        await session.wait_for_inference()
        await session.move_motor_steps(1, 2000)
        assert session.get_motor("auto", 1)["present_position"] == 2000

    run(body())


def test_move_motor_steps_clamps_out_of_range(session):
    async def body():
        await session.wait_for_inference()
        await session.move_motor_steps(1, 9999)
        motor = session.get_motor("auto", 1)
        assert motor["present_position"] == motor["range_max"]

    run(body())


def test_set_torque_specific_motors(session):
    async def body():
        await session.wait_for_inference()
        await session.set_torque([3], True)
        assert session.get_motor("auto", 3)["torque_enabled"] is True
        assert session.get_motor("auto", 4)["torque_enabled"] is False

    run(body())


def test_unknown_motor_id_raises(session):
    async def body():
        await session.wait_for_inference()
        with pytest.raises(RuntimeError, match="Motor 99 not found"):
            session.get_motor("auto", 99)

    run(body())
