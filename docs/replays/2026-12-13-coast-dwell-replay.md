# Coast dwell replay (2026-12-13), REPLAY ONLY, no road evidence

Routes 163, 165, 166, 167 of 2026-12-13, engaged above 8 m/s, no pedals: 99.6 min.
Method: the logged planner request and car state were fed open loop into the real `BoschLongitudinal` (HondaBoschCoast on,
coast learner loaded with the car's c0/c2 and every speed bin marked covered, as on the car after a few minutes). Base is
5d5e2226d6, fix is this change. Scripts are not committed (scratch).

| config | coast % | episodes | <0.3 s | p50 / p90 / max s | transitions/min | gas-coast-gas <=3 s per h |
|---|---|---|---|---|---|---|
| base | 12.39 | 245 | 32 | 1.76 / 7.11 / 37.4 | 5.31 | 51.2 |
| dwell 0.8 | 11.45 | 190 | 11 | 2.56 / 7.80 / 34.5 | 4.45 | 26.5 |
| dwell 1.2 | 11.68 | 186 | 11 | 2.64 / 7.86 / 34.5 | 4.37 | 23.5 |
| dwell 1.5 (chosen) | 11.92 | 161 | 8 | 3.00 / 8.16 / 57.6 | 4.02 | 19.3 |
| dwell 1.6 | 12.02 | 161 | 8 | 3.20 / 8.16 / 57.6 | 4.02 | 6.6 |

Override margin 0.30 fixed in all rows; not swept.
Largest force over coast force while coast was held: 0.22 base, 0.30 fix (never above the override).
Replay vs logged ACC_CONTROL (base, unseeded run): brake agree 99.52 %, gas-on agree 98.2 to 98.7 %.
Limits: the replay coast episodes (245, p50 1.76 s) do not match the 12-13 log analysis (64 episodes, p50 0.10 s), whose
state is gas command <= 10; the definitions differ (UNRESOLVED). Open loop, so a changed coast state changes learner samples and
later brake state (route 165 braking differs on 3088 to 4657 of 56333 ticks, brake onsets never later than base).

## Update 2026-12-14: speed-dependent plausibility bound (replay only, limited road evidence)

Upper bound on the learned decel is now 0.35 m/s^2 at 8 m/s rising linearly to 0.55 at 32 m/s (held above); the same bound clamps
the coast decel handed to the brake edge. Lower bound 0.08, c2 >= -5e-5 and the 8..32 m/s span are unchanged. Physics: c0 ~0.2 plus
0.5*1.2*0.63*v^2/1420 = 0.47 at 32 m/s; learned T(32) of routes 163/165/167 were 0.39/0.33/0.48. The DECEL_MAX 0.35 clamp in
clamp_decel capped the coast force for every speed, so it was made speed dependent too (table keeps the flat 0.35).

Routes 163/165/166/167 replayed unseeded from the car's initData learner state at the default span, no entry delay (the delay mechanism was removed)
(open-loop, base-behaviour drive, so the fix side's fuel cut is not measurable):

| route | plausible at start | coast % | episodes | gas-coast-gas/h | coast with request > +0.3 | TTC<4 s coasting (radarState / XCP) | brake onsets base / fix / logged |
|---|---|---|---|---|---|---|---|
| 163 | yes | 7.63 | 68 | 40.6 | 0 s | 0 / no XCP | 57 / 39 / 57 |
| 165 | yes (frozen at start; the live fit drifts implausible by the end but coast keeps running) | 11.94 | 53 | 45.2 | 0 s | 0 / 4.6 s (longest 0.86 s) | 34 / 27 / 35 |
| 166 | no (c2 = -1.93e-4) | 0 | 0 | 0 | 0 s | 0 / 0 | 30 / 30 / 30 |
| 167 | yes | 7.56 | 26 | 31.2 | 0 s | 0 / 1.56 s (longest 0.8 s) | 21 / 12 / 22 |

Decel requests inside the coast band (served by coast vs brake; base serves none by coast):

| route | band s | base brake % | fix coast % | fix brake % |
|---|---|---|---|---|
| 163 | 102.3 | 96.4 | 78.3 | 17.9 |
| 165 | 132.7 | 60.3 | 52.9 | 14.8 |
| 166 | 0 | n/a | n/a | n/a |
| 167 | 38.1 | 100 | 92.2 | 7.8 |

## Round 4 (2026-12-14): frozen plausibility, brake-delay check, review fixes

Plausibility is decided once per drive at load() / set_coast(True) and stored; learning continues and persists but cannot flip coast
mid-drive. A learner untrusted or implausible at load stays off until the next drive. PLAUSIBLE_T_MIN is now DECEL_MIN (0.10). The
BOSCH_A_COAST_ENTRY_S delay was deleted (entry margin +0.05 kept). Replay (static, open-loop, limited road evidence) of routes
163/165/166/167 with the same method gives the table above unchanged (coast %, episodes, brake onsets, band split).

Wrong-high learned decel check (unit level, static): fit T(8)=0.25, T(32)=0.549 loaded, v=30 m/s, real decel 0.40, request ramp from
-0.2. Brake request timing, base (coast off) vs coast: jerk 0.5 m/s^3: 0.08 s vs 0.50 s (delay 0.42 s, brake at request -0.45);
1.0: 0.04 vs 0.26 s (delay 0.22 s, -0.46); 2.0: 0.02 vs 0.14 s (delay 0.12 s, -0.48). The brake fires about 0.05-0.08 m/s^2 past the
real decel, 0.10 s / 0.06 s / 0.02 s after the request passes -0.40. No bound change and no lockout (the controller has no lead data).

Base XCP TTC<4 s time (replay): on gas 25.5/9.6/11.0 s, on brake 11.1/1.8/2.3 s (165/166/167); the fix moves 4.6 s (165) and 1.6 s
(167) of that from brake to coast (longest 0.86 s / 0.8 s).

