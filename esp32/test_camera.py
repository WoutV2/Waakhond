import network
import socket
import time
from HW_MechDog import MechDog

SSID = "YOUR_WIFI_SSID"
PASSWORD = "YOUR_WIFI_PASSWORD"
UDP_PORT = 5005


def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not wlan.isconnected():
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


def trigger_alarm_hardware(mechdog, active):
    if active:
        print(">>> ALERT! ALARM ON <<<")
        # Optional: add a physical reaction here (see tip below)
    else:
        print(">>> ALARM OFF <<<")


def handle_command(command, mechdog):
    print("Executing:", command)
    if command == "STOP":
        mechdog.move(0, 0)
        return "OK:STOP", True
    if command in ("DEFAULT", "STAND", "SIT"):
        mechdog.move(0, 0)
        if command != "SIT":
            mechdog.set_default_pose()
        return "OK:" + command, True
    if command == "ALARM":
        mechdog.move(0, 0)
        trigger_alarm_hardware(mechdog, True)
        return "OK:ALARM", True
    if command == "CLEAR_ALARM":
        trigger_alarm_hardware(mechdog, False)
        return "OK:CLEAR_ALARM", True
    if command == "DISTANCE":
        return "OK:DISTANCE:100.0", True
    if command == "SHUTDOWN":
        mechdog.move(0, 0)
        trigger_alarm_hardware(mechdog, False)
        return "OK:SHUTDOWN", False
    return "OK:IGNORED", True


def main():
    mechdog = MechDog()
    mechdog.set_default_pose()
    mechdog.move(0, 0)
    wlan = connect_wifi()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(0.1)
    print("Listening on UDP port", UDP_PORT)

    try:
        running = True
        while running:
            try:
                data, addr = sock.recvfrom(128)
            except OSError:
                continue
            cmd = data.decode("utf-8").strip().upper()
            reply, running = handle_command(cmd, mechdog)
            sock.sendto(reply.encode("utf-8"), addr)
    finally:
        mechdog.move(0, 0)
        sock.close()
        wlan.disconnect()
        print("Stopped")


main()
