"""MicroPython UDP server for the physical MechDog ESP32 (Opdracht 4)."""
print("[BOOT] Starting MechDog firmware")

import gc
import network
import socket
import time
import Hiwonder
import Hiwonder_IIC
from HW_MechDog import MechDog

gc.collect()
print("[BOOT] Imports done")

sonar = None

SSID = "Serhat Arslan my glorious twink"
PASSWORD = "20060618"

UDP_PORT = 5005
MAX_DURATION = 2.0

SIT_PITCH_DEGREES = -15
SIT_TRANSFORM_MS = 500

ALARM_BEEP_FREQ_HZ = 800
ALARM_BEEP_DURATION_MS = 100
ALARM_PULSE_INTERVAL_MS = 600

BARK_WOOF_TONES_HZ = (600, 450, 300)  # falling pitch
BARK_TONE_MS = 60
BARK_PAUSE_MS = 120

MOVEMENTS = {
    "FORWARD": (80, 0),
    "BACKWARD": (-50, 0),
    "TURN_LEFT": (50, 50),
    "TURN_RIGHT": (50, -50),
}


class ServerState:
    def __init__(self):
        self.is_sitting = False
        self.alarm_active = False
        self.alarm_next_ms = None
        self.movement_end = None


def _now_ms():
    ticks_ms = getattr(time, "ticks_ms", None)
    if callable(ticks_ms):
        return int(ticks_ms())
    return int(time.monotonic() * 1000)


def _elapsed_ms(now_ms, target_ms):
    ticks_diff = getattr(time, "ticks_diff", None)
    if callable(ticks_diff):
        return int(ticks_diff(now_ms, target_ms))
    return now_ms - target_ms


def connect_wifi(max_attempts=0):
    wlan = network.WLAN(network.STA_IF)
    if wlan.active() and wlan.isconnected():
        print("Connected! Robot IP:", wlan.ifconfig()[0])
        return wlan

    attempts = 0
    while max_attempts <= 0 or attempts < max_attempts:
        attempts += 1
        wlan.active(False)
        time.sleep(0.2)
        wlan.active(True)
        time.sleep(0.2)
        try:
            wlan.disconnect()
        except OSError:
            pass

        print("Connecting to Wi-Fi (attempt {})...".format(attempts))
        try:
            wlan.connect(SSID, PASSWORD)
        except OSError as error:
            print("Wi-Fi connect error:", error)
            time.sleep(2.0)
            continue

        for _ in range(30):
            if wlan.isconnected():
                print("Connected! Robot IP:", wlan.ifconfig()[0])
                return wlan
            time.sleep(0.5)

        print("Wi-Fi connection attempt timed out; retrying...")
        time.sleep(2.0)

    raise RuntimeError("Wi-Fi connection failed")


def ensure_wifi_connected(wlan):
    if wlan.isconnected():
        return False
    print("Wi-Fi lost, reconnecting...")
    wlan.active(False)
    time.sleep(0.2)
    wlan.active(True)
    time.sleep(0.2)
    try:
        wlan.connect(SSID, PASSWORD)
    except OSError as error:
        print("Wi-Fi reconnect error:", error)
        return False
    for _ in range(20):
        if wlan.isconnected():
            print("Wi-Fi restored:", wlan.ifconfig()[0])
            return True
        time.sleep(0.5)
    print("Wi-Fi reconnect attempt timed out")
    return False


def _stand_up(mechdog, state):
    mechdog.move(0, 0)
    mechdog.set_default_pose()
    time.sleep(0.5)
    state.is_sitting = False


def _pulse_alarm_buzzer(beep):
    if beep is None:
        return
    try:
        beep.playTone(ALARM_BEEP_FREQ_HZ, ALARM_BEEP_DURATION_MS, True)
    except Exception as error:
        print("Buzzer error:", repr(error))


def _bark(beep):
    """Bark once: two buzzer woofs."""
    if beep is None:
        return
    # TODO: check on the dog whether playTone(..., True) waits for the tone to end.
    # The sleep keeps the tones apart if it does not; if it does, total stays < 1 s.
    try:
        for woof in range(2):
            if woof:
                time.sleep(BARK_PAUSE_MS / 1000.0)
            for frequency in BARK_WOOF_TONES_HZ:
                beep.playTone(frequency, BARK_TONE_MS, True)
                time.sleep(BARK_TONE_MS / 1000.0)
    except Exception as error:
        print("Buzzer error:", repr(error))


def _clear_alarm_state(state):
    state.alarm_active = False
    state.alarm_next_ms = None


def _execute_instant_command(command, mechdog, beep, state):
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
            mechdog.transform([0, 0, 0], [0, SIT_PITCH_DEGREES, 0], SIT_TRANSFORM_MS)
            time.sleep(SIT_TRANSFORM_MS / 1000.0)
            state.is_sitting = True
        return "OK:SIT", True

    if command == "ALARM":
        mechdog.move(0, 0)
        state.alarm_active = True
        _pulse_alarm_buzzer(beep)
        state.alarm_next_ms = _now_ms() + ALARM_PULSE_INTERVAL_MS
        return "OK:ALARM", True

    if command == "CLEAR_ALARM":
        _clear_alarm_state(state)
        return "OK:CLEAR_ALARM", True

    if command == "BARK":
        _bark(beep)
        return "OK:BARK", True

    if command == "SHUTDOWN":
        mechdog.move(0, 0)
        _clear_alarm_state(state)
        return "OK:SHUTDOWN", False

    if command == "DISTANCE":
        distance = sonar.getDistance()
        if distance is None:
            return "ERROR:NO_DISTANCE", True
        return "OK:DISTANCE:{}".format(distance), True

    return None


def execute_command(command, mechdog, beep, state):
    print("Executing:", command)
    if command in ("STOP", "DEFAULT", "STAND", "SIT", "ALARM", "SHUTDOWN"):
        state.movement_end = None

    instant_result = _execute_instant_command(command, mechdog, beep, state)
    if instant_result is not None:
        return instant_result

    try:
        action, duration_text = command.split(":", 1)
        duration = float(duration_text)
    except (ValueError, AttributeError):
        return "ERROR:INVALID_COMMAND", True

    if action not in MOVEMENTS:
        return "ERROR:UNKNOWN_ACTION", True

    if not 0.1 <= duration <= MAX_DURATION:
        return "ERROR:INVALID_DURATION", True

    if state.is_sitting:
        _stand_up(mechdog, state)

    step_length, turn_angle = MOVEMENTS[action]
    mechdog.move(step_length, turn_angle)
    state.movement_end = _now_ms() + int(duration * 1000)
    return "OK:" + action, True


def update_movement(mechdog, state):
    if state.movement_end is None:
        return
    if _elapsed_ms(_now_ms(), state.movement_end) >= 0:
        mechdog.move(0, 0)
        state.movement_end = None
        print("[MOVEMENT] Movement completed")


def update_alarm(beep, state):
    if not state.alarm_active or state.alarm_next_ms is None:
        return
    now_ms = _now_ms()
    if _elapsed_ms(now_ms, state.alarm_next_ms) >= 0:
        _pulse_alarm_buzzer(beep)
        state.alarm_next_ms = now_ms + ALARM_PULSE_INTERVAL_MS


def _open_udp_socket(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    except (AttributeError, OSError):
        pass
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.1)
    return sock


def start_udp_server(mechdog, wlan, beep):
    state = ServerState()
    sock = _open_udp_socket(UDP_PORT)
    try:
        print("Listening on UDP port", UDP_PORT)
        running = True
        while running:
            if not wlan.isconnected():
                mechdog.move(0, 0)
                state.movement_end = None
                if ensure_wifi_connected(wlan):
                    sock.close()
                    gc.collect()
                    sock = _open_udp_socket(UDP_PORT)

            update_movement(mechdog, state)
            update_alarm(beep, state)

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
                print("Command failed:", command, repr(error))
                mechdog.move(0, 0)
                state.movement_end = None
                response = "ERROR:COMMAND_FAILED"
            sock.sendto(response.encode("utf-8"), address)
    finally:
        _clear_alarm_state(state)
        mechdog.move(0, 0)
        sock.close()
        print("UDP server stopped")


def main():
    global sonar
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
        gc.collect()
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
