/** Satellite photos (Planet Labs, CC BY-SA 4.0) and the map from our track coordinates to photo pixels: x = a*u + b*v + c, y = d*u + e*v + f. */
export const SAT: Record<string, { m: number[]; w: number; h: number }> = {
  "abu-dhabi": {
    "m": [
      1.1006,
      -0.2453,
      216.2128,
      0.2159,
      1.1219,
      81.213
    ],
    "w": 1402,
    "h": 789
  },
  "singapore": {
    "m": [
      1.0659,
      0.4649,
      -58.5684,
      -0.4239,
      1.0417,
      319.3183
    ],
    "w": 1183,
    "h": 789
  },
  "belgian": {
    "m": [
      1.0329,
      -0.0348,
      85.423,
      0.0277,
      1.0464,
      41.7349
    ],
    "w": 1183,
    "h": 789
  },
  "italian": {
    "m": [
      1.2282,
      0.0227,
      32.3337,
      -0.0219,
      1.2212,
      92.5434
    ],
    "w": 1402,
    "h": 789
  },
  "british": {
    "m": [
      1.0154,
      -0.0295,
      81.5975,
      0.0364,
      1.0148,
      113.5342
    ],
    "w": 1188,
    "h": 789
  },
  "united-states": {
    "m": [
      1.2475,
      0.0176,
      62.6986,
      0.0075,
      1.2794,
      25.6022
    ],
    "w": 1402,
    "h": 789
  }
}
