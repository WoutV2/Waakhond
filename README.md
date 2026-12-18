# Opdracht 4 — De Waakhond (Proof of Concept)

Een modulaire, demo-klare Proof of Concept voor **De Waakhond** met:
- **3 gelijktijdige taken** (`patrol_loop`, `detection_loop`, `analysis_loop`) en nette `Ctrl+C` afsluiting
- **Detectie alleen in stilstand** (`PATROLLING -> SETTLING -> WATCHING -> ALERTING`) langs een vaste patrouilleroute met zit- en observatiepauzes om valse alarmen tijdens het lopen te voorkomen
- **Lokale Ollama Gemma 4 (`VLM_MODEL=gemma4:e4b`)** VLM-analyse met strikte privacy-prompt (alleen gedrag & voorwerpen, geen gezichtsherkenning of persoonskenmerken)
- **Discord Webhook** meldingen met JPEG-snapshot en automatische retry/backoff (of lokale dry-run als geen webhook is ingesteld)
- **MockRobot** (zonder Docker via `mock`, of via LavinMQ met `mock_robot.py`) én **ESP32 UDP** adapter
- **Streamlit dashboard** voor live status, snapshot spotlight en responstijden (`< 10s` SLA)

---

## Architectuur

```mermaid
flowchart LR
    CAM["CameraStream (Webcam 0 / ESP32-S3 MJPEG)"] --> T2["Task 2: Stationary Detector (alleen in WATCHING)"]
    T1["Task 1: Patrol Loop (Walk -> Sit -> Settle -> Watch)"] --> ROB["RobotAdapter (Mock / AMQP / ESP32 UDP)"]
    T2 -->|"3 opeenvolgende frames"| T3["Task 3: Analysis & Alert Worker"]
    T3 -->|"STOP + Observe + ALARM"| ROB
    T3 --> VLM["Ollama Gemma 4 (gemma4:e4b)"]
    VLM --> DC["Discord Webhook + Snapshot"]
    VLM --> STORE["data/incidents.jsonl + snapshots/"]
    STORE --> UI["Streamlit Dashboard (dashboard.py)"]
```

---

## Snelstart voor de Demo (PowerShell)

Voer onderstaande commando's uit vanuit de `waakhond/` map:

### 1. Eenmalige setup
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```
*(Zorg dat Ollama draait met `gemma4:e4b` beschikbaar — zie `ollama list`. Optioneel: vul `DISCORD_WEBHOOK_URL=` in `.env` in om echte foto-meldingen in Discord te krijgen.)*

### 2. Start de Waakhond met live preview (Terminal 1)
```powershell
.\.venv\Scripts\python.exe watchdog_app.py --preview
```
Handige flags:
- `--stationary-only` — blijft stilstaan zonder patrouillestappen (`SETTLING -> WATCHING`)
- `--camera synthetic` — test zonder fysieke webcam
- `--backend amqp` — praat via LavinMQ met `mock_robot.py`
- `--backend udp` — praat rechtstreeks via UDP met de fysieke ESP32 MechDog

### 3. Start het Streamlit Dashboard (Terminal 2)
```powershell
.\.venv\Scripts\streamlit.exe run dashboard.py
```

### 4. Optioneel: Volledige AMQP MockRobot demo met LavinMQ
```powershell
docker compose up -d
# Terminal A:
.\.venv\Scripts\python.exe mock_robot.py
# Terminal B:
.\.venv\Scripts\python.exe watchdog_app.py --preview --backend amqp
```

---

## Blaffen testen

De hond blaft met de buzzer: twee korte "woefs" met dalende toon.

**Thuis (mock, geen hond nodig).** De laptop speelt twee dalende piepjes (alleen op Windows):

```powershell
.\.venv\Scripts\python.exe tools\bark_test.py
```

**Op de echte hond.** Upload `esp32/main.py` zoals het team dat altijd doet (MicroPython, **niet** via Arduino), vul `ROBOT_IP` in `.env` in en run:

```powershell
.\.venv\Scripts\python.exe tools\bark_test.py --backend udp
```

---

## Hoe teamgenoten hierop kunnen inhaken

- **Fysieke MechDog & ESP32**: flash [esp32_watchdog_template.py](esp32/esp32_watchdog_template.py) met Wi-Fi gegevens, vul `ROBOT_IP` in `.env` in en run met `--backend udp`.
- **ESP32-S3 Camera**: zet `CAMERA_SOURCE=http://<esp32-cam-ip>:81/stream` in `.env` (of geef `--camera http://...` mee). Het beeld wordt dan automatisch 180° gedraaid; pas dat aan met `CAMERA_ROTATE` (0, 90, 180 of 270).
- **Nieuwe trigger- of alertlogica**: alle modules zitten geïsoleerd in `src/` (`detector.py`, `vlm_analyzer.py`, `notifier.py`, `robot_adapter.py`).

---


## Offline Tests Draaien

Alle unit- en integratietests draaien 100% offline (geen webcam, Ollama of Discord nodig):

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```
