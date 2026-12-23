"""Read/write a real ST3215 motor's position-control PID gains (EEPROM PCoef/DCoef/
ICoef, addresses 0x15/0x16/0x17).

Built for the live diagnosis that ElRobot's calibration (`software/drivers/st3215/src/
presets.rs`'s `ELROBOT_PID = { p: 16, i: 0, d: 0 }`) leaves every motor with no
integral term, which produces a permanent steady-state position error under sustained
load (gravity) -- the motor moves partway toward a commanded goal and stops there
indefinitely, with modest non-maxed current, never closing the gap. See
`software/station/mcp/norma_station_mcp/session.py`'s `JOINT_SAFE_MIN_NORMALIZED` and
`MIN_SAFE_Z_M` docstrings for how that symptom was first (incompletely) diagnosed.

Talks to the real station over TCP (STATION_HOST, default localhost:8888) -- this is
not testable under STATION_MOCK=1 in any meaningful way: fake_station.py's FakeMotor
has zero dynamics (present_position snaps to goal_position instantly, no load, no
PID simulation), so it can't validate whether a gain change actually fixes anything,
only that this script's wire-level command shape doesn't crash.

EEPROM writes use reg_write + action (buffered write + explicit trigger), mirroring
`calibrator.rs`'s `send_eeprom_write` -- a plain `write` to an EEPROM address is not
known to reliably persist on this hardware/protocol, so don't simplify this to a
sync_write like the RAM-register scripts used earlier in this debugging session.

Run directly for a quick read:
    uv run --project software/station/mcp python debug_pid.py read 6

Or import read_pid/write_pid for an interactive session.
"""

from __future__ import annotations

import asyncio
import sys

from norma_station_mcp.paths import setup_import_paths

setup_import_paths()

from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402
from target.gen_python.protobuf.station import commands, drivers  # noqa: E402

from norma_station_mcp.session import StationSession, send_commands  # noqa: E402

PCOEF_ADDR = 0x15
DCOEF_ADDR = 0x16
ICOEF_ADDR = 0x17
LOCK_ADDR = 0x37


def _sync_write(resolved_serial: str, address: int, motor_id: int, value: bytes):
    return commands.DriverCommand(
        type=drivers.StationCommandType.STC_ST3215_COMMAND,
        body=st3215.Command(
            target_bus_serial=resolved_serial,
            sync_write=st3215.ST3215SyncWriteCommand(
                address=address,
                motors=[st3215.ST3215SyncWriteCommand_MotorWrite(motor_id=motor_id, value=value)],
            ),
        ).encode(),
    )


def _reg_write(resolved_serial: str, motor_id: int, address: int, value: bytes):
    return commands.DriverCommand(
        type=drivers.StationCommandType.STC_ST3215_COMMAND,
        body=st3215.Command(
            target_bus_serial=resolved_serial,
            reg_write=st3215.ST3215RegWriteCommand(motor_id=motor_id, address=address, value=value),
        ).encode(),
    )


def _action(resolved_serial: str, motor_id: int):
    return commands.DriverCommand(
        type=drivers.StationCommandType.STC_ST3215_COMMAND,
        body=st3215.Command(
            target_bus_serial=resolved_serial,
            action=st3215.ST3215ActionCommand(motor_id=motor_id),
        ).encode(),
    )


async def read_pid(session: StationSession, motor_id: int, bus_serial: str = "auto") -> dict[str, int]:
    """Read back the motor's actual current PCoef/DCoef/ICoef -- don't assume
    presets.rs's constant is what's really on the motor (calibration may have run
    with different values historically, or never run at all)."""
    await session.ensure_connected()
    await session.wait_for_inference()
    resolved_serial, bus, _profile = session._resolve_bus(bus_serial)
    motor_reader = next(m for m in (bus.get_motors() or []) if m.get_id() == motor_id)
    state = bytes(motor_reader.get_state())
    return {
        "p": state[PCOEF_ADDR] if len(state) > PCOEF_ADDR else None,
        "d": state[DCOEF_ADDR] if len(state) > DCOEF_ADDR else None,
        "i": state[ICOEF_ADDR] if len(state) > ICOEF_ADDR else None,
    }


async def write_pid(
    session: StationSession,
    motor_id: int,
    *,
    p: int | None = None,
    i: int | None = None,
    d: int | None = None,
    bus_serial: str = "auto",
    verify: bool = True,
) -> dict[str, int]:
    """Write only the given gains (None = leave unchanged) to EEPROM, via the same
    unlock -> reg_write -> action -> lock sequence calibrator.rs uses. Touches *only*
    PCoef/DCoef/ICoef -- no torque/speed/accel/offset/range changes, ever.

    Returns the read-back values after writing (verify=True, default) so the caller
    can confirm the write actually took effect rather than assuming it did.
    """
    await session.ensure_connected()
    await session.wait_for_inference()
    resolved_serial, _, _profile = session._resolve_bus(bus_serial)

    before = await read_pid(session, motor_id, bus_serial)
    print(f"motor {motor_id} PID before: {before}")

    writes = []
    if p is not None:
        writes.append((PCOEF_ADDR, p))
    if d is not None:
        writes.append((DCOEF_ADDR, d))
    if i is not None:
        writes.append((ICOEF_ADDR, i))
    if not writes:
        raise ValueError("write_pid called with no p/i/d values to write")

    cmds = [_sync_write(resolved_serial, LOCK_ADDR, motor_id, bytes([0]))]  # unlock
    for address, value in writes:
        cmds.append(_reg_write(resolved_serial, motor_id, address, bytes([value])))
        cmds.append(_action(resolved_serial, motor_id))
    cmds.append(_sync_write(resolved_serial, LOCK_ADDR, motor_id, bytes([1])))  # re-lock

    await send_commands(session.client, cmds)
    await asyncio.sleep(0.2)  # let the new state propagate through an inference frame

    after = await read_pid(session, motor_id, bus_serial)
    print(f"motor {motor_id} PID after:  {after}")

    if verify:
        for address, value in writes:
            key = {PCOEF_ADDR: "p", DCOEF_ADDR: "d", ICOEF_ADDR: "i"}[address]
            if after[key] != value:
                raise RuntimeError(
                    f"motor {motor_id}: wrote {key}={value} but read back {after[key]} -- "
                    "write did not take effect, do not trust the new gains are active"
                )
    return after


async def _main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        print("\nUsage: debug_pid.py read <motor_id>")
        print("       debug_pid.py write <motor_id> [p=N] [i=N] [d=N]")
        return

    action_name, motor_id_str = sys.argv[1], sys.argv[2]
    motor_id = int(motor_id_str)
    session = StationSession()

    if action_name == "read":
        print(await read_pid(session, motor_id))
        return

    if action_name == "write":
        kwargs: dict[str, int] = {}
        for arg in sys.argv[3:]:
            key, _, value = arg.partition("=")
            if key not in ("p", "i", "d"):
                raise ValueError(f"unknown gain {key!r}, expected p/i/d")
            kwargs[key] = int(value)
        await write_pid(session, motor_id, **kwargs)
        return

    raise ValueError(f"unknown action {action_name!r}, expected read/write")


if __name__ == "__main__":
    asyncio.run(_main())
