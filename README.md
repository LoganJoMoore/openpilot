# Honda Bosch-A XCP Radar Unlock & Survey Branch

Branch: `Biscuit-Labs/openpilot` — `Honda-ATM-Angle-v3only-xcp-radar`

This branch provides the Honda/Acura Bosch-A (`36802-*`) XCP radar pipeline (Panda `0x1EC00079` XCP carve-out + `xcpd` + `XcpRadarLogger` + `XcpFwSurvey`), plus a standalone parked-only SSH utility ([`enable_bosch_a_xcp.py`](openpilot/starpilot/car/honda/enable_bosch_a_xcp.py)) to unlock read-only XCP flash access on stock radars and capture/reconstruct `Array B` memory layouts from new firmware variants.

---

## How the Two Locks Work

A stock Honda Bosch-A radar (`36802-*`) has **two separate XCP gates**:

1. **Radar NVM Enable Flag (`UDS DID 0xFD07`, byte `7` or byte `6`) — Manual, One-Time While Parked:**
   - Installing openpilot **does not** modify radar NVM automatically. Writing `2E FD 07` requires UDS service access (`0x18DAB0F1`), which normal Panda driving safety blocks.
   - Until this flag is set, the radar does not reply to XCP `CONNECT` (`0x1EC00079`). You unlock it **once** over SSH while parked using [`enable_bosch_a_xcp.py`](openpilot/starpilot/car/honda/enable_bosch_a_xcp.py), which saves an immutable factory backup first.
2. **Per-Session XCP Seed/Key (`0xF8`/`0xF7` on `0x1EC00079`) — Automatic After Step 1:**
   - Once `DID 0xFD07` is enabled on your radar and **XCP Radar Assist (Bosch-A) (Beta)** (`AlphaHondaXcpRadarAssist`) is turned on in **Galaxy** (it is not in the on-device settings), `xcpd` unlocks XCP sessions automatically on every boot/drive using Panda's whitelisted read-only XCP safety carve-out. The setting is read once when the car starts, so after changing it, switch the car off and on again.

---

## Supported & Pre-Mapped Firmware Table

| Firmware | Family / Header | `FD07` Length (Enable Byte) | `ARRAY_B_BASE` | `REC0` | Kin / Lat Offsets | Live Logger Behavior |
| --- | --- | --- | --- | --- | --- | --- |
| `36802-TBA-A150` | 16 B header | 48 B (`byte[7]`) | `0x400371A4` | `0x400371B4` | `+16` / `+22` | Active on drive |
| `36802-TBA-A160` | 16 B header | 48 B (`byte[7]`) | `0x400371C4` | `0x400371D4` | `+16` / `+22` | Active on drive |
| `36802-TGH-A140` | 16 B header | 48 B (`byte[7]`) | `0x4003695C` | `0x4003696C` | `+16` / `+22` | Active on drive |
| `36802-TLA-A070` | 8 B header | 47 B (`byte[6]`) | `0x40034CA8` | `0x40034CB0` | `+18` / `+24` | Active on drive |
| `36802-TLA-A080` | 8 B header | 47 B (`byte[6]`) | `0x400333E8` | `0x400333F0` | `+18` / `+24` | Active on drive (layout from parked flash survey only; not yet checked on a drive) |
| `36802-TVA-A170` | 8 B header | 48 B (`byte[7]`) | `0x40034F94` | `0x40034F9C` | `+18` / `+24` | Active on drive |
| `36802-TVA-A180` | 8 B header | 48 B (`byte[7]`) | `0x40034FB4` | `0x40034FBC` | `+18` / `+24` | Active on drive |
| `36802-TWA-A080` | 8 B header | auto-detected | `0x40035074` | `0x4003507C` | `+18` / `+24` | Active on drive (layout from complete flash survey only; not yet checked on a drive) |
| `36802-TWA-A210` | 8 B header | 48 B (`byte[7]`) | `0x400350B4` | `0x400350BC` | `+18` / `+24` | Active on drive |
| `36802-TWA-A330` | 16 B header | auto-detected | `0x400363AC` | `0x400363BC` | `+16` / `+22` | Active on drive (layout from complete flash survey only; not yet checked on a drive) |
| `36802-TGG-A070` | 8 B header | 47 B (`byte[6]`) | `0x40033968` | `0x40033970` | `+18` / `+24` | Active on drive |
| `36802-TGG-G060` | 8 B header | 47 B (`byte[6]`) | `0x40034C48` | `0x40034C50` | `+18` / `+24` | Active on drive |
| `36802-TJB-A050` | 8 B header | 48 B (`byte[7]`) | `0x400350B4` | `0x400350BC` | `+18` / `+24` | Active on drive |
| `36802-TXM-A080` | 8 B header | 48 B (`byte[7]`) | `0x40036094` | `0x4003609C` | `+18` / `+24` | Active on drive |
| `36802-TNY-A030` | 16 B header | 48 B (`byte[7]`) | `0x400360FC` | `0x4003610C` | `+16` / `+22` | Active on drive (layout seen parked only; not yet checked on a drive) |
| `36802-THR-A220` | 16 B header | auto-detected | `0x4003928C` | `0x4003929C` | `+16` / `+22` | Active on drive (layout from parked flash survey only; not yet checked on a drive) |
| Any other `36802-*` | Unmapped | `47` or `48` B auto-detected | Reconstructed from flash | `base + hdr` | Reconstructed | Logger **fail-closed**; runs parked-only `rlog` flash survey |

---

## Requirements & Safety Rules

- **Vehicle:** Honda or Acura with a Bosch-A millimeter-wave radar (`36802-*` — not Bosch radarless, not CAN-FD).
- **Device:** Comma 3X or Comma 4 with SSH enabled (**Settings → Network → Enable SSH**).
- **Parked Only:** Any script or write command that touches `DID 0xFD07` or runs XCP survey requires the car to be **stationary in Park (`P`)** with **ignition ON** (Accessory/ON or engine idling in Park). Never run `--enable`, `--disable`, or `--restore` while moving.

---

## Step-by-Step Instructions

### Step 1 — Install the Fork

- **Option A — Fresh install (on the Comma screen):**
  Tap **Custom Software** during setup and enter:
  ```text
  https://installer.comma.ai/Biscuit-Labs/Honda-ATM-Angle-v3only-xcp-radar
  ```
- **Option B — Switch branches over SSH (if already on `Biscuit-Labs/openpilot`):**
  ```bash
  ssh comma@<device-ip>
  cd /data/openpilot
  git remote set-branches origin Honda-ATM-Angle-v3only-xcp-radar
  git fetch origin Honda-ATM-Angle-v3only-xcp-radar
  git checkout -B Honda-ATM-Angle-v3only-xcp-radar origin/Honda-ATM-Angle-v3only-xcp-radar
  sudo reboot
  ```
  The installer clones a single branch, so a plain `git fetch origin <branch>` only fills `FETCH_HEAD` and `git checkout <branch>` fails with `pathspec ... did not match`. `set-branches` points `origin` at this branch (and drops the old one, so a later `git pull` doesn't fail on a branch this fork doesn't have).

### Step 2 — SSH In and Stop `openpilot` / `pandad`

Stop `openpilot` so `pandad` releases the USB/SPI handle to the Panda:

```bash
ssh comma@<device-ip>
tmux kill-server && sleep 2
```

### Step 3 — Read-Only Status Check

Inspect your radar's current XCP state, firmware string (`22 F1 81`), and `DID 0xFD07` payload without writing anything to NVM:

```bash
python3 /data/openpilot/openpilot/starpilot/car/honda/enable_bosch_a_xcp.py --status
```

Example output on an un-unlocked radar:

```text
XCP pre-check CONNECT: NO REPLY (locked)
Radar FW (22 F1 81): 36802-TBA-A150
DID 0xFD07 (48B): 010d27182100000000000000000000000000000000000000000000000000000000000000000000000000000000000000  [byte[7] = 0x00]
```

### Step 4 — Unlock XCP & Capture Constructor Flash Survey (`--enable --parked --survey`)

With the vehicle **in Park (P)** and **ignition ON**, run:

```bash
python3 /data/openpilot/openpilot/starpilot/car/honda/enable_bosch_a_xcp.py --enable --parked --survey
```

What this command does:

1. **Safety gates:** Verifies `pandad` is stopped, Panda is not in bootstub, ignition is ON, passive CAN `0x158` (`ENGINE_DATA`) speed in `SAFETY_SILENT` is `< 0.5 km/h`, and radar firmware `22 F1 81` starts with `36802-`.
2. **Immutable backup:** Reads current `DID 0xFD07` in session `10 60` (`27 61/62`) and saves both a timestamped JSON backup and a never-overwritten `/data/xcp_fd07_backups/<FW>_fd07_factory_original.json` (`O_CREAT | O_EXCL` + `fsync`).
3. **Single-byte enable + verification:** Flips only `byte[7]` (`48` B payloads) or `byte[6]` (`47` B `TLA`/`TGG` payloads) to `0x01` via `2E FD 07` (handling `0x78` `ResponsePending`), verifies `6E FD 07` ACK and exact `22 FD 07` readback, and verifies live XCP `CONNECT` + `SEED/KEY` + 64-byte flash banner read (`0x00030000`).
4. **Targeted 4 KB survey:** Reads up to 10 targeted constructor pages (`0x000A6000`–`0x000AF000`) inside application flash `[0x00030000, 0x00180000)`, stopping as soon as the PowerPC VLE constructor anchor resolves `ARRAY_B_BASE`, writes `/data/xcp_fd07_backups/<FW>_xcp_survey.json`, and prints a ready-to-paste `_ArrayBLayout(...)`.
5. **Cleanup (`finally`):** Sends XCP `DISCONNECT` (`0xFE`), UDS Default Session (`10 01`), and resets Panda to `SAFETY_SILENT`.

Reboot the Comma device afterward so `openpilot` and `pandad` restart cleanly:

```bash
sudo reboot
```

### Step 5 — Enable XCP in openpilot UI

1. After reboot, enable **XCP Radar Assist (Bosch-A) (Beta)** (`AlphaHondaXcpRadarAssist`) in **Galaxy**. It is in two places (same toggle):
   - **Vehicle Settings → XCP Radar Assist (Bosch-A) (Beta)**
   - **Long Planner → XCP Radar Assist (Bosch-A) (Beta)**

   The toggle appears only in Galaxy, and only after the device has recognized your car (start the car once on this branch). The setting is read once when the car starts, so after changing it, switch the car off and on again. It is hidden on release branches and on Hondas outside the supported Bosch-A list (radarless and CAN FD Hondas included).
2. **If your FW is in the pre-mapped table:** `xcpd` immediately begins low-latency `Array B` reads on your next drive.
3. **If your FW is unmapped:** `XcpRadarLogger` fails closed (`enabled = False`) so it never reads wrong RAM offsets while driving, and `xcpd` automatically runs `XcpFwSurvey` while parked.

### Step 6 — Sharing Data for Unmapped Radars

If your radar firmware is not in the table yet, share **either**:

- **Option A (Fastest — from Step 4):** Paste the printed `_ArrayBLayout(...)` output or copy `/data/xcp_fd07_backups/<FW>_xcp_survey.json` off the device with `scp`:
  ```bash
  scp comma@<device-ip>:/data/xcp_fd07_backups/*_xcp_survey.json .
  ```
- **Option B (Automatic via `rlog`):** With **XCP Radar Assist (Bosch-A) (Beta)** enabled, turn ignition ON and sit in **Park** for ~30–60 seconds so `xcpd` logs the flash banner and 1–5 constructor pages into the route `rlog`, let the route upload to **Konik Stable** ([stable.konik.ai](https://stable.konik.ai)), and share the **route ID / Konik link**. This fork uploads to Konik only, not comma connect. The survey is in the full `rlog`, which is not uploaded automatically: open the route on Konik Stable and request the full logs (rlogs) for it.

### Step 7 — Offline Reconstruction from a Shared Route (Maintainers)

Once someone shares a route ID or downloaded `rlog` folder, reconstruct their exact `_ArrayBLayout(...)` and optionally export the raw 4 KB pages:

```bash
python3 -m openpilot.starpilot.car.honda.extract_xcp_survey_from_rlog "<route_id_or_rlog_dir>" --export-pages /tmp/pages_out
```

Add the printed `_ArrayBLayout(...)` entry to `_ARRAY_B_LAYOUT_BY_FW` in [`openpilot/starpilot/car/honda/xcp_radar_logger.py`](openpilot/starpilot/car/honda/xcp_radar_logger.py).

### Step 8 — Revert Back to Stock Anytime (Parked Only)

If you no longer want XCP access, do all four of these. The restore command only changes the radar's stored flag; the openpilot toggle and the radar's running state are separate.

1. **Turn off the toggle first.** Disable **XCP Radar Assist (Bosch-A) (Beta)** (`AlphaHondaXcpRadarAssist`) in settings, so `xcpd` stops trying to open XCP sessions.
2. **Restore the radar's original `DID 0xFD07` bytes** from the factory backup (or set the enable byte back to `0x00` with `--disable --parked`):

   ```bash
   ssh comma@<device-ip>
   tmux kill-server && sleep 2
   python3 /data/openpilot/openpilot/starpilot/car/honda/enable_bosch_a_xcp.py \
     --restore /data/xcp_fd07_backups/<FW>_fd07_factory_original.json --parked
   ```

   The factory backup is the bytes the tool read before its **first** write on this radar. If the radar was already unlocked by another tool before that first write, the backup holds the unlocked value and `--restore` prints `already 0x01; skipping NVM write`. In that case use `--disable --parked` instead.
3. **Cycle the ignition, not just the comma.** `sudo reboot` does not power-cycle the radar, and some radars only re-read NVM at startup. Turn the car fully OFF for at least 5 seconds, then back ON.
4. **Verify** with `--status` (no writes): `DID 0xFD07` should show the enable byte as `0x00`, and XCP `CONNECT` should get no reply.

---

## Troubleshooting

- **`pandad is still running`:** Run `tmux kill-server && sleep 2` and retry.
- **`Ignition appears OFF`:** Turn the car to Accessory/ON mode or idle in Park (for bench setups with no ignition line, `--allow-ignition-off` bypasses this check).
- **`Vehicle moving (... km/h)`:** Stop completely and shift into Park (`P`) before retrying.
- **`XCP CONNECT still failed` right after `FD07` write:** On some radars, reboot/cycle ignition OFF for 5 seconds then back ON so the radar re-reads NVM at startup, then verify with `python3 /data/openpilot/openpilot/starpilot/car/honda/enable_bosch_a_xcp.py --survey-only`.
- **`--survey` on an already-unlocked radar:** Use `--survey-only` (performs no UDS session changes or `FD07` writes).
- **Survey pages time out (`WARN: survey page 0x... unreadable`) on firmware not in the table:**
  - **Update first.** Builds before the panda heartbeat fix (PR #233, 2026-12-11) let the panda drop to `SAFETY_SILENT` about 5 s into the survey, so every page after that timed out. On THR-A220 that looked like "the constructor is somewhere else". It wasn't: page `0x000AF000` holds the THR-A220 constructor, and the default survey reads it once the link stays up. On an updated build, the survey stops after 3 unreadable pages in a row and prints `the XCP link looks dead`.
  - **If a few pages fail but others read**, the survey skips the bad pages and keeps going. If it still reports no layout, re-run just the failed pages with `--survey-only --survey-pages 0xADDR,0xADDR`.
  - **If the default pages all read but no `_ArrayBLayout(...)` is printed**, the constructor may sit outside `0x000A6000`–`0x000AF000` on that firmware. Scan wider: `--survey-only --survey-scan 0x30000 0x180000`. This reads up to 336 4 KB pages (it stops once the layout resolves) and can take several minutes; keep the car parked with ignition ON the whole time. Send the resulting `<FW>_xcp_survey.json` to a maintainer.
  - **If even the 64-byte banner read fails**, XCP is not unlocked on that radar; see `XCP CONNECT still failed` above.

---

# StarPilot


[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-blue?logo=readthedocs&logoColor=white)](https://deepwiki.com/StarPilotHQ/StarPilot)
[![Discord](https://img.shields.io/discord/1387432184121393333?label=Discord)](https://firestar.link/discord)
[![Last Updated](https://img.shields.io/github/last-commit/StarPilotHQ/StarPilot)](https://github.com/StarPilotHQ/StarPilot)
[![Wiki](https://img.shields.io/badge/Wiki-StarPilot-blue?logo=wiki)](https://wiki.firestar.link)
[![App Store](https://img.shields.io/badge/App_Store-black?logo=apple&logoColor=white)](https://firestar.link/ios)
[![Google Play](https://img.shields.io/badge/Google_Play-green?logo=googleplay&logoColor=white)](https://firestar.link/android)

StarPilot is an open source driver assistance system for comma 3, 3X, and 4. This branch is where you can try StarPilot 7.0.

## What's on testing

* **Lane Centering 2.0** can keep the car centered when only one lane line is visible in certain scenarios. When lane markings are unreliable, it falls back to the driving model's path.
* **Enhanced Stops** improves stops at stop signs and traffic lights. Vision Stop Sign Detection uses the road camera to recognize stop signs.
* **Custom Controllers** improve turning behavior on supported vehicles. The Firestar Lateral Method adapts steering to your car, and StarPilot's longitudinal planner manages acceleration and braking on supported radar and vision-only configurations.
* **Custom Models** let you choose from community fine tunes in Galaxy's Model Manager.
* **On-Device UI Replay** lets you review a recorded drive with the driving interface overlaid on the footage.

## StarPort and companion apps

**StarPort** puts the driving display on a compatible Android Auto head unit, with navigation, music controls, and model connection status. Use Mapbox or Google Maps for route guidance, and play audio through compatible car speakers with Spotify Connect or phone audio.

**Galaxy** lets you change settings, download models, update StarPilot, run diagnostics, and manage dashcam footage from your phone. The native apps connect over Wi-Fi, Firestar Link (HTTPS), or Bluetooth. [Download for iOS](https://firestar.link/ios) · [Download for Android](https://firestar.link/android)

## Getting started

Find supported hardware, installation steps, and settings in the [StarPilot wiki](https://wiki.firestar.link). Ask questions in the [community Discord](https://firestar.link/discord) or [open a driving support ticket](https://firestar.link/logs).

## More driving and device features

* Always On Lateral keeps steering assistance available independently of adaptive cruise on supported vehicles.
* Speed Limit Controller uses dashboard, map, or vision data. Curve Speed Controller learns from how you take curves.
* Driving Profiles and Traffic Mode, adjustable alert volume, and vehicle-specific tuning.
* Bluetooth keyboards, controllers, and steering wheel remotes.
* Sentry Mode records motion while parked. V-ASM uses the driver-facing camera to detect vehicles alongside the car.

## GM-only Features

* Increased LKAS fault resiliency
* ASCM_INT and SASCM support
* Custom lateral torque controller, with special tuning for Bolts
* 50% extra torque on 2017 Chevy Bolt
* Improved lateral and longitudinal tuning
* Dashboard cruise control display speed spoofing for vehicles with pedal interceptor
* Extra steering wheel button functionality for vehicles with pedal interceptor
* Optional toggle to boot comma when remote starting your vehicle

## Development

Dependencies are included as ordinary source folders. No recursive submodule checkout is needed. [upstream-sync.json](upstream-sync.json) records the openpilot baseline and the source revisions used for vendored dependencies.

The familiar development entry points are retained:

| Command | Purpose |
| --- | --- |
| `./build` | Build the device software using the matching AGNOS environment |
| `./build --panda` | Build the supported Panda firmware targets |
| `./c3` | Open the comma 3 interface on a development host |
| `./c4` | Open the comma four interface on a development host |
| `./onroad` | Open the onroad development view |
| `./dev` | Use the isolated host development environment |
| `./test` | Run local pre-push regression checks without changing device artifacts |

See the [build guide](docs/how-to/laptop-device-build.md) for setup, prerequisites, and target-specific behavior. The [UI guide](openpilot/starpilot/ui/README.md) describes desktop previews and their limits.

## Testing and vehicle support

StarPilot retains upstream vehicle and Panda safety interfaces and adds regression coverage for its custom behavior. The [safety workflow](.github/workflows/safety.yaml) and feature tests cover distinct parts of the system. A passing interface test, model comparison, or bench run does not establish driving support for every configuration.

Support depends on the vehicle configuration and enabled feature. An existing vehicle identifier or settings page does not by itself establish driving support. Model Laboratory currently exposes management controls, but paired driving inference remains unavailable pending integration and Chestnut validation.

## Integrations and credits

StarPilot builds on [comma.ai's openpilot](https://comma.ai/openpilot), which provides automated lane centering, adaptive cruise control, lane change assist, and driver monitoring.

* **JetLink** is an experimental integration with Zeph Leggett / ZoomPilot's host software. Run a larger driving model on a compatible USB-connected laptop, phone, tablet, or Jetson. See the [JetLink setup and hardware guide](openpilot/starpilot/models/JETLINK.md).
* **Chestnut eGPU** is supported on comma 3, 3X, and 4. The 3 and 3X may need additional GPS setup. The model switcher also supports comma's tinygrad driving models.
* Additional vehicle and hardware integrations include the comma pedal interceptor, Toyota SDSU, ZSS and CAN filter configurations, pre-AP Tesla, Ford, and Polestar 2.

Ford-specific lateral-control and vehicle-support work includes substantial adaptations from
[BluePilot](https://github.com/BluePilotDev/bluepilot/tree/bp-7.0), principally developed by
[Alan Polk](https://github.com/alan-polk) with additional BluePilot contributors. StarPilot's
implementation has since diverged, but that does not erase its lineage. See [CREDITS.md](CREDITS.md)
for the code-level provenance and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for applicable
upstream notices and terms. BluePilot and its contributors do not maintain or endorse StarPilot;
please direct support requests for this adaptation to the StarPilot project.

Hyundai, Kia, and Genesis angle steering and related vehicle support include substantial adaptations
from [sunnypilot](https://github.com/sunnypilot/sunnypilot/tree/hkg-angle-steering-2025) and its
[opendbc angle-steering branch](https://github.com/sunnypilot/opendbc/tree/hkg-angle-steering-2025).
StarPilot's implementation has diverged significantly; the upstream contributors do not maintain
this adaptation. Detailed code lineage is recorded in [CREDITS.md](CREDITS.md).

## Third-Party Notices

* Portions of this software include modified versions of the Material Design Icons provided by Google under the Apache License 2.0. A copy of the license is included in the `LICENSE-MDI` file.
* Ford support includes software adapted from BluePilot's `bp-7.0` branch. The source repository contains both a standard MIT notice and a separate custom SUNNYPILOT LLC notice; StarPilot preserves both in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* Hyundai, Kia, and Genesis support includes software adapted directly from sunnypilot's HKG angle-steering branch and sunnypilot/opendbc. StarPilot preserves the applicable notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

> This project uses software from Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring permission for use.

## Branch note: `honda-hu-dash-map-ptm` (head-unit feed on Honda-PTM-Testing)

This branch is Biscuit-Labs `Honda-PTM-Testing` (`7c83d1df7c`) plus StarPort's channel-13 head-unit feed
(`openpilot/starpilot/system/starport/hu_feed.py`) ported from fork commit `5044693486`. StarPilot-only.

- **Schema (additive only):** `Navigation.routeCongestion @14`, `Instruction.exitDegrees..toward @7-@12`,
  `StarPilotCarState.headUnitGps @4`. Ordinals differ from the fork's, so logs are not wire-compatible with it.
  `cereal/gen/cpp` and `libcereal.a` are not regenerated here; rebuild with the repo toolchain.
- **Lanes:** PTM keeps text lanes (`directions`, `activeDirection`). `hu_feed.lane_row` maps them to the head
  unit's bitmask (straight 1 … slight left 128). Merge arrows (256/512) cannot be derived and are never sent.
- **Published by `navigation/route_engine.py` + `runtime.py`** (ported from `5044693486`): `routeCongestion` (Mapbox
  `congestion` annotation, one level per preview point, refreshed every 5 min through Directions Refresh),
  `exitDegrees`/`exitNumber`/`drivingLeft` (roundabout), `roadName`/`roadRef` (step name/ref) and `toward` (banner
  secondary line, else the next road's destinations). Lanes are still PTM's text lanes. Only static and
  stub-runner checks so far: no live Mapbox request or drive. Not ported: the fork's `endWhenOffroad` setting
  (`runtime.end_if_offroad`, needs `owner.py`/Galaxy changes) and its intersection-lane / merge-arrow lane fallbacks.
- **Behaviour change:** `starport/network.py` now yields the other Wi-Fi interface after joining the car's AP.
- **Verification: static only.** Compile, import/name resolution and the added unit tests under a stub runner.
  Full pytest, a real head unit and a drive have not been run.
