# F1 Race Strategy Intelligence Engine

**What should the driver do on the next lap?**

A 2026 Formula 1 driver has three things to spend: tyres, battery and track position. This engine reads public telemetry, works out what is not published, and gives one order a lap: pit, attack, defend, save, charge or look after the tyres. It also paints the plan on the road: where to use battery and where to win it back.

## Pages

| Page | What it shows |
|---|---|
| Driver | A real race on a telemetry wall: the order for this lap, the circuit from above with every car on it, speed, pedal and battery traces against the car ahead, and the car with its tyre temperatures |
| Circuits | The battery plan drawn on each circuit on the 2027 calendar, with save, normal and attack laps |
| Does it work? | Every test, including the ones it fails |
| How it works | The method in plain words |

## The models

| Part | Method | Learns from |
|---|---|---|
| Battery sensor | Physics: wheel power minus engine and drag, checked against the FIA energy limits | 2026 telemetry, lap by lap, starting from earlier races |
| Tyre temperature sensor | Two-layer heat model with Pirelli's pressure relation | 2026 telemetry |
| Tyre wear | LightGBM on tyre age, track and air temperature, humidity, wind, circuit | 128,206 race laps, 2022 to 2026 |
| Pass chance | Logistic regression on tyre age, compound, gap, pace, battery use, circuit | 2025 and 2026 |
| Pit stop search | Monte Carlo of the rest of the race | The models above |
| Battery tactics | Dynamic programme over the next six laps, against the car ahead and behind | The models above |
| Lap energy plan | Lap simulator that places battery where it saves most time | FIA 2026 and 2027 limits |

## Results on races the models had not seen

Models for round *n* are trained only on earlier seasons and rounds before *n*. Tested on rounds 6 to 23 of 2026.

| Test | Engine | Compared with |
|---|---|---|
| Pass on the next lap, log loss (lower is better) | **0.192** | 0.197 without battery, 0.198 without tyres, 0.293 average rate |
| Pass within 5 laps, AUC | **0.79** | 0.50 is chance |
| Pace through a stint, error | **0.80%** | 0.88% trained on 2026 only, 0.90% no model |
| Finishing order from 25% distance, average error | **1.86 places** | 2.33, everyone holds position |
| Finishing order from half distance | **1.65 places** | 1.85 |
| Finishing order from 75% distance | 1.48 places | **1.40** |

Cars that used over 1 MJ more battery than the car ahead passed it on the *next* lap 16% of the time, against 6% when they used about the same. On the same lap there was almost no effect. That is why the engine sets a pass up one lap early.

## Limits

- Battery level and tyre temperature are estimates. Nobody outside a team can check them exactly. Battery level is roughest in the first 15 laps.
- The battery estimate made pass forecasts better in 12 of the 18 test races, not all of them.
- The sensors never use a later lap (`python pipeline/check_live.py` proves it). The track shape and the lap energy plan are taken as known before the start. In the replays they come from the same race.
- Tyre temperature did not improve any forecast, so it is shown on the dash and drives no order.
- It is better at saying how to attack than when.
- Late in a race it adds little, and it does not handle rain.
- The tests use recorded races. They show what goes with passing, not proof of cause, and no driver has used it.

## Run it

```bash
cd web
npm install
npm run dev        # http://localhost:5173
npm test
```

Rebuild the data and models (downloads a lot of public data with git):

```bash
pip install -r pipeline/requirements.txt
python pipeline/fetch.py
python pipeline/export.py
python pipeline/check_live.py
python pipeline/stream.py
python pipeline/fixtures.py
cd web && npm run backtest && npm run advice
```

## Live sessions

The site plays three recorded 2026 races at race speed, and each order uses only what had happened by that moment. `npm run live` starts a local bridge to OpenF1's paid live feed. It has been tested against a stand-in server only, and the driver screen is not connected to it yet. OpenF1's live plan is for personal use, so a public site must not rebroadcast it.

## Deploy

Live at https://f1-race-strategy.snehsinternetactivities.workers.dev on Cloudflare Workers. There is no server to run.

To host your own copy: Workers & Pages > Create application, pick this repository, set the path to `/web`, the build command to `npm run build` and the deploy command to `npx wrangler deploy`.

## Data

- [TracingInsights 2022 to 2026](https://github.com/TracingInsights) (Apache 2.0): laps, tyres, overtakes, telemetry
- [F1DB](https://github.com/f1db/f1db) (CC BY 4.0): results and the 2027 calendar
- Satellite photos: [Planet Labs](https://commons.wikimedia.org/wiki/Category:SkySat) (CC BY-SA 4.0), cropped, darkened and faded at the edges. The files in `web/public/img` made from them carry the same licence
- Car photo: [Jen Ross](https://commons.wikimedia.org/wiki/File:2022_Formula_One_car_at_the_2021_British_Grand_Prix_(51350002179).jpg) (CC BY 2.0), cut out, marks removed, panels tinted
- [f1-circuits](https://github.com/bacinger/f1-circuits) (MIT): outlines for circuits without usable 2026 GPS

Independent project. Not connected to Formula 1, the FIA or any team.
