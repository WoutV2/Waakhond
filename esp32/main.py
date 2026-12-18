"""MicroPython UDP server template for the physical MechDog ESP32 (Opdracht 4).

Provides UDP command handling for forward/backward patrol movement plus:
- Pitch-based SIT / STAND posture transitions
- Camera-alert-only ALARM / CLEAR_ALARM buzzer feedback (no ultrasonic sensor)
- Wi-Fi auto-reconnect helper (`ensure_wifi_connected`)
- BARK: buzzer "woof woof"

Flash onto the ESP32 with SSID/PASSWORD filled in when integrating the real robot.
"""
print("[BOOT] Starting MechDog firmware")

import network
import socket
import time
import Hiwonder
import Hiwonder_IIC
from HW_MechDog import MechDog

print("[BOOT] Imports done")

sonar = None  # created in main(), after MechDog()

# Wi-Fi configuration (fill in before flashing to ESP32)
SSID = "oplus_co_aphltq"
PASSWORD = "pxgl0485"

UDP_PORT = 5005
MAX_DURATION = 2.0

SIT_PITCH_DEGREES = -15
SIT_TRANSFORM_MS = 500

ALARM_BEEP_FREQ_HZ = 800
ALARM_BEEP_DURATION_MS = 100

BARK_WOOF_TONES_HZ = (600, 450, 300)  # falling pitch
BARK_TONE_MS = 60
BARK_PAUSE_MS = 120

MOVEMENTS: dict[str, tuple[int, int]] = {
    "FORWARD": (80, 0),
    "BACKWARD": (-50, 0),
    # 50 as in the Hiwonder voice example; 20 turned too wide to escape a narrow passage.
    "TURN_LEFT": (50, 50),
    "TURN_RIGHT": (50, -50),
}


# class ServerState:
#     """Mutable posture and buzzer state tracked by the UDP command loop."""

#     def __init__(self) -> None:
#         self.is_sitting = False
#         self.alarm_active = False

class ServerState:
    def __init__(self) -> None:
        self.is_sitting = False
        self.alarm_active = False
        self.movement_end = None


def connect_wifi() -> object:
    """Connect the ESP32 to the configured Wi-Fi network."""
    wlan = network.WLAN(network.STA_IF)
    if wlan.active() and wlan.isconnected():
        print("Connected! Robot IP:", wlan.ifconfig()[0])
        return wlan

    # Reset STA state so an already-connecting driver does not raise Wifi Internal Error.
    wlan.active(False)
    time.sleep(0.2)
    wlan.active(True)
    time.sleep(0.2)
    try:
        wlan.disconnect()
    except OSError:
        pass

    print("Connecting to Wi-Fi...")
    wlan.connect(SSID, PASSWORD)
    for _ in range(30):
        if wlan.isconnected():
            break
        time.sleep(0.5)

    if not wlan.isconnected():
        raise RuntimeError("Wi-Fi connection failed")

    print("Connected! Robot IP:", wlan.ifconfig()[0])
    return wlan


def ensure_wifi_connected(wlan: object) -> None:
    """Reconnect Wi-Fi automatically if the connection dropped during patrol."""
    if wlan.isconnected():
        return
    print("Wi-Fi lost, reconnecting...")
    wlan.active(False)
    time.sleep(0.2)
    wlan.active(True)
    time.sleep(0.2)
    try:
        wlan.connect(SSID, PASSWORD)
    except OSError as error:
        print("Wi-Fi reconnect error:", error)
        return
    for _ in range(20):
        if wlan.isconnected():
            print("Wi-Fi restored:", wlan.ifconfig()[0])
            return
        time.sleep(0.5)
    print("Wi-Fi reconnect attempt timed out")


def _stand_up(mechdog: object, state: ServerState) -> None:
    """Return MechDog to its default standing pose and clear the sitting flag."""
    mechdog.move(0, 0)
    mechdog.set_default_pose()
    time.sleep(0.5)
    state.is_sitting = False


def _pulse_alarm_buzzer(beep: object) -> None:
    """Trigger one short buzzer beep."""
    beep.playTone(ALARM_BEEP_FREQ_HZ, ALARM_BEEP_DURATION_MS, True)


def _bark(beep: object) -> None:
    """Bark once: two buzzer woofs."""
    # TODO: check on the dog whether playTone(..., True) waits for the tone to end.
    # The sleep keeps the tones apart if it does not; if it does, total stays < 1 s.
    for woof in range(2):
        if woof:
            time.sleep(BARK_PAUSE_MS / 1000.0)
        for frequency in BARK_WOOF_TONES_HZ:
            beep.playTone(frequency, BARK_TONE_MS, True)
            time.sleep(BARK_TONE_MS / 1000.0)


def _execute_instant_command(
    command: str,
    mechdog: object,
    beep: object,
    state: ServerState,
) -> tuple[str, bool] | None:
    """Handle non-timed UDP commands, or return None if `command` is timed."""
    if command == "STOP":
        mechdog.move(0, 0)
        return "OK:STOP", True

    if command in ("DEFAULT", "STAND"):
        _stand_up(mechdog, state)
        return "OK:" + command, True

    if command == "SIT":
        mechdog.move(0, 0)
        if not state.is_sitting:
            mechdog.set_default_pose()
            mechdog.transform(
                [0, 0, 0],
                [0, SIT_PITCH_DEGREES, 0],
                SIT_TRANSFORM_MS,
            )
            time.sleep(SIT_TRANSFORM_MS / 1000.0)
            state.is_sitting = True
        return "OK:SIT", True

    if command == "ALARM":
        mechdog.move(0, 0)
        state.alarm_active = True
        _pulse_alarm_buzzer(beep)
        return "OK:ALARM", True

    if command == "CLEAR_ALARM":
        state.alarm_active = False
        return "OK:CLEAR_ALARM", True

    if command == "BARK":
        _bark(beep)
        return "OK:BARK", True

    if command == "SHUTDOWN":
        mechdog.move(0, 0)
        state.alarm_active = False
        return "OK:SHUTDOWN", False

    if command == "DISTANCE":
        distance = sonar.getDistance()

        if distance is None:
            return "ERROR:NO_DISTANCE", True

        return "OK:DISTANCE:{}".format(distance), True

    return None


# def execute_command(
#     command: str,
#     mechdog: object,
#     beep: object,
#     state: ServerState,
# ) -> tuple[str, bool]:
#     """Execute one Waakhond UDP command and return `(response_str, keep_running)`."""
#     print("Executing:", command)
#     instant_result = _execute_instant_command(command, mechdog, beep, state)
#     if instant_result is not None:
#         return instant_result

#     try:
#         action, duration_text = command.split(":", 1)
#         duration = float(duration_text)
#     except (ValueError, AttributeError):
#         return "ERROR:INVALID_COMMAND", True

#     if action not in MOVEMENTS:
#         return "ERROR:UNKNOWN_ACTION", True

#     if not 0.1 <= duration <= MAX_DURATION:
#         return "ERROR:INVALID_DURATION", True

#     if state.is_sitting:
#         _stand_up(mechdog, state)

#     step_length, turn_angle = MOVEMENTS[action]
#     try:
#         mechdog.move(step_length, turn_angle)
#         time.sleep(duration)
#     finally:
#         mechdog.move(0, 0)

#     return "OK:" + action, True


def execute_command(
    command: str,
    mechdog: object,
    beep: object,
    state: ServerState,
) -> tuple[str, bool]:
    """Execute UDP commands without blocking during movement."""

    print("Executing:", command)

    # Commands that must interrupt an ongoing movement.
    if command in (
        "STOP", "DEFAULT", "STAND", "SIT", "ALARM", "SHUTDOWN"
    ):
        state.movement_end = None

    # Handle instant commands.
    instant_result = _execute_instant_command(
        command, mechdog, beep, state
    )

    if instant_result is not None:
        return instant_result

    # Parse timed movement command.
    try:
        action, duration_text = command.split(":", 1)
        duration = float(duration_text)
    except (ValueError, AttributeError):
        return "ERROR:INVALID_COMMAND", True

    if action not in MOVEMENTS:
        return "ERROR:UNKNOWN_ACTION", True

    if not 0.1 <= duration <= MAX_DURATION:
        return "ERROR:INVALID_DURATION", True

    # Stand up first if the robot is sitting.
    if state.is_sitting:
        _stand_up(mechdog, state)

    step_length, turn_angle = MOVEMENTS[action]

    # Start movement without waiting for it to finish.
    mechdog.move(step_length, turn_angle)

    # Remember when movement should stop.
    state.movement_end = time.ticks_add(
        time.ticks_ms(),
        int(duration * 1000)
    )

    return "OK:" + action, True



def update_movement(
    mechdog: object,
    state: ServerState,
) -> None:
    """Stop the robot when its movement duration has expired."""

    if state.movement_end is None:
        return

    if time.ticks_diff(
        time.ticks_ms(),
        state.movement_end
    ) >= 0:
        mechdog.move(0, 0)
        state.movement_end = None
        print("[MOVEMENT] Movement completed")



def start_udp_server(mechdog: object, wlan: object, beep: object) -> None:
    """Listen for UDP commands while monitoring Wi-Fi health and alarm pulsing."""
    state = ServerState()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("0.0.0.0", UDP_PORT))
        sock.settimeout(0.1)
        print("Listening on UDP port", UDP_PORT)

        running = True
        while running:
            ensure_wifi_connected(wlan)

            # Check whether the current movement should stop.
            update_movement(mechdog, state)

            try:
                data, address = sock.recvfrom(128)
            except OSError:
                continue

            try:
                command = data.decode("utf-8").strip().upper()
            except UnicodeError as error:
                print("Invalid UTF-8 UDP payload:", error)
                sock.sendto(b"ERROR:INVALID_COMMAND", address)
                continue

            try:
                response, running = execute_command(command, mechdog, beep, state)
            except Exception as error:
                # One failing command (e.g. sensor error) must not take the robot offline.
                print("Command failed:", command, repr(error))
                mechdog.move(0, 0)
                state.movement_end = None
                response = "ERROR:COMMAND_FAILED"
            sock.sendto(response.encode("utf-8"), address)
    finally:
        state.alarm_active = False
        mechdog.move(0, 0)
        sock.close()
        print("UDP server stopped")


def main() -> None:
    """Initialize MechDog, buzzer, and Wi-Fi, then run the Waakhond UDP server."""
    global sonar
    # Same order as the Hiwonder examples: MechDog first, then I2C sonar, then buzzer.
    mechdog = MechDog()
    print("[BOOT] MechDog initialized")
    sonar = Hiwonder_IIC.I2CSonar(Hiwonder_IIC.IIC(1))
    print("[BOOT] Sonar initialized")
    beep = Hiwonder.Buzzer()
    print("[BOOT] Buzzer initialized")
    wlan = None
    try:
        mechdog.set_default_pose()
        mechdog.move(0, 0)
        wlan = connect_wifi()
        start_udp_server(mechdog, wlan, beep)
    finally:
        mechdog.move(0, 0)
        if wlan is not None:
            wlan.disconnect()
            wlan.active(False)
            print("Wi-Fi disconnected")
        print("MechDog Waakhond stopped")


if __name__ == "__main__":
    main()

