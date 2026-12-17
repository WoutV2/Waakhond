# Handoff: De Waakhond (opdracht 4, MechDog)

Stand van **17 december 2026, 20:55**. Geschreven voor de volgende sessie.

## 1. Eerst lezen

- **Er staat niet-gecommit werk op branch `patrouille`.** Niet wisselen, resetten of stashen zonder dat te weten.
- **Niet blind committen:** `esp32/esp32_watchdog_template.py` en `esp32/CameraWebServer/CameraWebServer.ino` bevatten nu het **echte hotspotwachtwoord**. Zet er eerst `YOUR_WIFI_SSID` / `YOUR_WIFI_PASSWORD` in.
- **Nieuwste ontwijkcode is nog niet op de echte hond getest**, alleen met een nagebootste hond en unit-tests.
- **`patrouille` mist de VLM-fixes** (valse personen, opwarmen). Die zitten in `fix/vlm-false-person` en `main`.
- De laptop zat bij het schrijven op wifi `TheLodge`. Hond en camera waren toen **niet bereikbaar**; daarvoor moet de laptop op de hotspot.
- De gebruiker schrijft Nederlands en wil korte, concrete stappen.

### Eerstvolgende stappen

1. Nieuwe ontwijkcode testen op de hond (zie 4 en 6). Logs en eventueel video vragen.
2. Wachtwoorden uit de twee bestanden halen en het werk op `patrouille` committen (nog niet gevraagd/goedgekeurd).
3. `fix/vlm-false-person` in `patrouille` samenvoegen. Dit is twee keer voorgesteld; de gebruiker heeft nog **geen antwoord** gegeven.
4. Openstaande vereisten afwerken (zie 9).

## 2. Project

- Repo: `https://github.com/WoutV2/Waakhond.git`
- Map: `C:\Users\robbe\OneDrive\Bureaublad\School\trending-topics\project`
- Opdracht: `C:\Users\robbe\Downloads\opdrachten MechDog 2026.pdf`, opdracht 4 (blz. 6-7). Uitbreidingen waren bij de controle bewust nog niet aan de orde.
- Python: `.venv\Scripts\python.exe` (3.12). Anaconda of de systeem-Python missen pakketten.
- VLM: Ollama met `gemma4:e4b`, lokaal op poort 11434.

Werking: drie threads in `src/engine.py` (patrouille, detectie, analyse). Toestanden: `PATROLLING -> SETTLING -> WATCHING -> ALERTING`. Detectie alleen zittend en in `WATCHING`. Bij beweging: 2 s wachten, foto, VLM, opslaan in `data/`, Discord.

| Bestand | Inhoud |
|---|---|
| `src/engine.py` | patrouille, ontwijken, incidentafhandeling |
| `src/robot_adapter.py` | mock, AMQP en UDP naar de hond |
| `src/vlm_analyzer.py` | prompts en Ollama-aanroep |
| `src/camera.py`, `src/detector.py` | beeld en bewegingsdetectie |
| `src/notifier.py`, `src/storage.py` | Discord en opslag |
| `esp32/esp32_watchdog_template.py` | script op de hond, daar als `main.py` |
| `esp32/CameraWebServer/` | Arduino-sketch van de camera |

## 3. Git

| Branch | Commit | Inhoud |
|---|---|---|
| `patrouille` (actief) | `1c24939` + lokaal werk | patrouille met afstandssensor |
| `fix/vlm-false-person` | `d94d8db` | VLM-promptfix + `main` samengevoegd |
| `origin/main` | `e8ab7dc` | o.a. voor/na-foto's, ontdubbeling, kaders, opwarmen |
| `master` (lokaal) | `89eed51` | oud |

Beide branches zijn gelijk met hun versie op GitHub.

**Niet gecommit op `patrouille`:** `engine.py`, `robot_adapter.py`, `esp32_watchdog_template.py`, `CameraWebServer.ino`, `tests/test_engine_and_resilience.py` (en dit bestand, dat nieuw is).

**Samenvoegen:** `patrouille` loopt 19 commits achter op `fix/vlm-false-person` en 15 op `main`. Een proefmerge geeft in beide gevallen alleen een conflict in `src/engine.py`. Let dan op:

- Behoud de patrouille van deze branch (`_read_distance`, `_turn_away`, `_sit_and_watch`, `_run_patrol_cycle`) en de incidentafhandeling van `main`.
- De patrouille van `main` doet `move_...()` en direct daarna `stop()`. Dat kan hier **niet** meer: de hond antwoordt nu aan het *begin* van een beweging, dus `stop()` breekt die meteen af.
- `engine.py` bevat nog grote weggecommentarieerde blokken (oude patrouille). Die mogen weg bij het samenvoegen.
- De tests van `main` voor de oude patrouille vervallen; de nieuwe test is `test_patrol_walks_watches_and_turns_on_distance`.
- `main` stuurt alarm en Discord standaard pas vanaf risico `middel` (`ALARM_MIN_RISK`, `DISCORD_MIN_RISK`). In het voorbeeldrapport van de opdracht gaat het alarm ook af bij `laag`.
- `VLM_KEEP_ALIVE` stond op `8h`, maar is in `d94d8db` ("revert to assignment specified times") bewust teruggezet naar `15m`. Na 15 stille minuten is de eerste melding dus weer traag (11-19,5 s gemeten). In de opdracht staat geen regel die 15 minuten voorschrijft; overleg dit.

## 4. Opstarten

1. Hotspot aan op **2,4 GHz**. Naam: zie `SSID` in `esp32_watchdog_template.py`.
2. Laptop op **dezelfde hotspot** (niet `TheLodge`, `eduroam` of `Howest`).
3. Ollama starten; controleren met `ollama list`.
4. Hond aan, ongeveer 15 s wachten. De camera zit op een IIC-poort van de hond (alleen voor stroom).
5. Hond op de grond, vrije ruimte voor en 50 cm achter hem. **Hij loopt meteen.**

```powershell
.venv\Scripts\python.exe watchdog_app.py --preview --backend udp
```

Stoppen met `q` in het previewvenster. Dashboard:

```powershell
.venv\Scripts\streamlit.exe run dashboard.py
```

Tests (17 slaagden):

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

Gebruik `tests`: zonder die map pakt pytest ook `esp32/test_camera.py` op, en dat faalt.

Belangrijkste waarden in `.env` (staat niet in git):

```
ROBOT_BACKEND=mock            # daarom --backend udp meegeven
ROBOT_IP=10.44.34.206
CAMERA_SOURCE=http://10.44.34.227:81/stream
DISCORD_WEBHOOK_URL=          # leeg; de gebruiker zegt dat Discord wel werkt
```

De IP-adressen kunnen veranderen na een herstart van de hotspot. De hond toont zijn adres bij het opstarten in de Hiwonder Python Editor, de camera op de seriële monitor (115200 baud).

`OBSTACLE_DISTANCE_CM` en `PATROL_STEP_SECONDS` in `.env` hebben op deze branch **geen effect**; de waarden staan vast in `engine.py`.

## 5. Hardware

### Hond (ESP32, MicroPython 1.21)

- UDP-poort 5005. Commando's: `STOP`, `STAND`, `SIT`, `ALARM`, `CLEAR_ALARM`, `DISTANCE`, `SHUTDOWN`, `FORWARD:s`, `BACKWARD:s`, `TURN_LEFT:s`, `TURN_RIGHT:s`. Maximaal 2,0 s per beweging.
- Script uploaden: Hiwonder Python Editor, oude `main.py` verwijderen, nieuwe hernoemen naar `main.py`, daarna **volledig uit en aan**. Een zachte herstart kan de firmware laten crashen.
- **Nooit flashen met Arduino**: dat wist de firmware en de servokalibratie.
- Goede start: `[BOOT] Starting` -> `Imports done` -> `MechDog initialized` -> `Sonar initialized` -> `Buzzer initialized` -> `Connected! Robot IP` -> `Listening on UDP port 5005`.
- Op de hond staat een werkende versie met `getDistance()`; hij gaf afstanden terug. Of exact de nieuwste bestandsversie (met `[BOOT]`-volgorde) erop staat, is niet gecontroleerd.

### Camera (ESP32-S3, 8 MB flash, 8 MB PSRAM)

- MAC `a0:85:e3:fb:04:dc`, was `COM4` via USB (CH340).
- Stream: `http://<ip>:81/stream`, 240x240, ongeveer 13 beelden/s. Maar **een kijker tegelijk**.
- De eigen sketch stond er al op met een oude hotspot. Alleen naam en wachtwoord zijn in het bestaande programma vervangen, omdat het ESP32-pakket voor Arduino bijna 2 GB is. Functie `/bmp` werkt daardoor niet meer goed; die wordt niet gebruikt.
- Reservekopie van voor de aanpassing: `..\camera-backup\camera_backup.bin`. **Niet delen**, er staan oude wifigegevens in.
- In een testbeeld leek het beeld mogelijk ondersteboven; nooit bevestigd.

**Hotspot veranderd?** Dan moeten hond en camera allebei aangepast worden. Voor de camera:

1. Zet de nieuwe gegevens in `CameraWebServer.ino`. De truc werkt alleen met een wachtwoord van precies 8 tekens en een naam van hoogstens 32.
2. Camera via USB aansluiten, hond loskoppelen, `pip install esptool==4.8.1` in een aparte venv.
3. Controleer met `python -m esptool --port COMx chip_id` dat er **ESP32-S3** staat. Staat er ESP32, dan is het de hond: stoppen.
4. Vanuit `..\handoff-tools`: `python camera_wifi_patch.py`, daarna `python -m esptool --chip esp32s3 --port COMx --baud 460800 write_flash 0x10000 app_new.bin`.

Anders: gewoon flashen met Arduino IDE (esp32 3.x, ESP32S3 Dev Module, OPI PSRAM, 8MB, Huge APP, USB CDC On Boot uit).

## 6. Ontwijken van obstakels

Gemeten op de echte hond (logs + video `C:\Users\robbe\Downloads\20261217_204327.mp4`):

- De hond kan **niet op de plaats draaien**. `TURN_RIGHT` is `move(50, -20)`: vooruit in een bocht.
- Een draai van 2 s is ongeveer **22 graden**. Vooruit ongeveer 8 cm/s; achteruit en draaien geschat op 5 cm/s.
- De sensor ziet de **vloer op ongeveer 51-58 cm**, welke kant hij ook op kijkt. "Vrij" kan dus niet hoger dan ~50 cm gecontroleerd worden.
- Foutwaarden `6142.3` en `6553.5` betekenen: geen echo. Zonder pauze tussen metingen kwamen ze vaak voor, vanaf 0,06 s pauze niet bij stilstand. Ook losse uitschieters (26 cm, dan 289 cm).
- Lage, smalle of zachte dingen (voet van een toren, kabels, been) ziet hij slecht.

Huidige werking in `src/engine.py`:

1. Vooruit in stapjes van 0,3 s, telkens meten.
2. Minder dan `OBSTACLE_CM = 30`: stoppen, zitten, `WATCHING`.
3. Daarna kleinste van 3 metingen. Is die onder `CLEAR_CM = 40`, dan `_turn_away()`; anders gewoon verder lopen.
4. `_turn_away()`: achteruit als er minder dan 40 cm is (hoogstens 2x na elkaar, achteruit ziet hij niets), anders draaien, tot `TURNS = 7` (~150 graden).

| Nagebootste hond (100 keer) | Vorige versie | Nu |
|---|---|---|
| Obstakel geraakt | 23 | 0 |
| Weggekomen | 69 | 100 |
| Gemiddeld aantal bewegingen | 27 | 10 |

Met `TURNS = 5` raakte hij het obstakel als hij schuin aankwam; 6 was net genoeg, 7 heeft marge. De simulatie is een vlakke muur, dus hoeken en kleine ruimtes zijn niet getest.

Verwachte logregels: `[PATROL] 18 cm -> achteruit`, `[PATROL] 45 cm -> draaien (3/7)`.

Idee als dit niet genoeg is: achteruit draaien met `move(-50, hoek)`. Dat vraagt een nieuw commando in het ESP32-script en is nooit geprobeerd.

## 7. Opgeloste problemen

| Probleem | Oorzaak | Oplossing |
|---|---|---|
| `Timeout waiting for ESP32 reply` | script riep `get_distance_cm()` aan, dat niet bestaat; crashte bij de eerste afstandsvraag | `getDistance()`; fout in een commando geeft nu `ERROR:COMMAND_FAILED` in plaats van een crash |
| Hond loopt blind door bij sensorfout | adapter gaf 100 cm terug | geeft nu `None`; de hond stopt |
| Kijken na zitten crashte | `_wait_watching_window` was weggecommentarieerd | hersteld |
| Draaien werd geweigerd | 3 s gevraagd, 2 s toegestaan | 2 s |
| Firmwarecrash na upload | waarschijnlijk zachte herstart; sensor werd ook voor `MechDog()` gestart | volgorde zoals Hiwonder, volledig uit/aan |
| Hond vond geen wifi | wifi zat vast, daarna verkeerde hotspotgegevens | wifi gereset, gegevens aangepast |
| VLM meldt personen bij een lege deur | vraag aan het model ging over "gedrag" | neutrale vraag + expliciete regel (alleen op `fix/vlm-false-person` en `main`) |
| Alle meldingen "niet beschikbaar" na 2 s | Ollama stond uit | Ollama starten |

## 8. VLM-metingen

- Eerste prompts op foto's van de echte lege deur: 56 van 60 keer een persoon verzonnen. Met de definitieve prompts: 0 van 80 (twee foto's, met variaties in licht en ruis).
- Personen herkend: 68 van 68. Iemand half in beeld aan de rand: 20 van 40.
- `main` heeft daarna de prompts uitgebreid en stuurt twee foto's mee (voor/na). Daarvoor zijn deze cijfers **niet opnieuw gemeten**.
- Op `patrouille` staan nog de oude prompts: 3 van 3 keer een verzonnen persoon op een foto van een deur.
- Analysetijd met geladen model ongeveer 1 s; koud 11-19,5 s. De opgeslagen latentie telt de 2 s wachttijd en Discord niet mee.
- Getest en afgevallen: temperatuur 0, en een apart ja/nee-veld voor "persoon zichtbaar".

## 9. Vereisten opdracht 4

| Vereiste | Stand |
|---|---|
| Patrouille en obstakels ontwijken | werkt, nieuwste versie nog testen op de hond |
| Detectie in stilstand | klaar |
| Rapport met foto binnen 10 s | webhook invullen en totale tijd meten |
| Max. 1 vals alarm in 5 min, lege ruimte | **nooit gemeten** |
| Taken naast elkaar, proper stoppen | klaar |
| Verbinding herstelt zich | zit in de code; op de hond niet bewust getest |
| Alarm met licht en geluid | alleen een korte piep; **leds ontbreken**. Sonar heeft leds: `sonar.setRGB(0, r, g, b)` volgens Hiwonder |
| AI praat alleen via de broker | **niet voldaan**: rechtstreeks UDP, geen bridge LavinMQ -> hond |
| Noodstop met aparte stop-queue | ontbreekt. Het ESP32-script leest nu wel berichten tijdens het lopen, dus `STOP` kan een beweging onderbreken |
| README met starten, modellen en prompts | prompts ontbreken; `docker compose` verwijst naar een bestand dat niet bestaat |
| Demovideo en reflectie van een pagina | niet in de repo |

Leveropdracht: ook gemeten latentie en geschatte kost per interactie in de reflectie.

## 10. Beveiliging en privacy

- Oude hotspotgegevens staan in de git-geschiedenis op GitHub. Verander dat wachtwoord als de hotspot nog gebruikt wordt.
- Ook het huidige wachtwoord is in de chat gedeeld; na de demo veranderen.
- `data/` (foto's van herkenbare personen) en `.env` staan in `.gitignore`. Niet delen of inleveren zonder controle.

## 11. Hulpscripts

In `..\handoff-tools` (buiten de repo). Uitvoeren **vanuit de projectmap**, behalve `camera_wifi_patch.py`:

| Script | Doel |
|---|---|
| `sim_esp32_udp.py <script>` | draait het echte ESP32-script op een nagebootste hond |
| `sim_ontwijken.py <handoff-tools-map>` | vergelijkt het ontwijken met `engine_prev.py` |
| `camera_stream_test.py <uitvoermap>` | test de stream; IP-adres staat vast in het script |
| `vlm_prompt_vergelijken.py <seed>` | vergelijkt prompts; hoort bij `fix/vlm-false-person` en de foto's in `data/` |
| `camera_wifi_patch.py` | maakt `app_new.bin` met nieuwe wifigegevens |

Voorbeeld:

```powershell
.venv\Scripts\python.exe -X utf8 ..\handoff-tools\sim_ontwijken.py ..\handoff-tools
```
