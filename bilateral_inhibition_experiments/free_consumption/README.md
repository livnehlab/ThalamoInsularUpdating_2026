# Free Consumption Analysis

Analysis of home-cage free water (when thirsty) and food (when hungry or satiated) consumption during bilateral optogenetic inhibition (Thalamus -> InsCtx axons),
control vs. opto days.

## Structure

```
configurations.py                       shared mouse data (WATER_MICE, FOOD_MICE,
                                        SATIATED_MICE) and paths

body_weight.py                          body weight, control vs. opto (water
                                        and food mice, separately)
water_free_consumption.py               free water consumption: total rewards
                                        (ml) over a session
water_free_consumption_normalized.py    cumulative lick curves over time,
                                        normalized to each mouse's control
                                        licks at minute 20, with per-timepoint
                                        significance
food_free_consumption.py                free food consumption: last
                                        measurement (change from baseline)
food_free_consumption_normalized.py     food consumption over repeated
                                        measurements, normalized to each
                                        mouse's final control value, with
                                        per-timepoint significance
food_satiated_vs_hungry.py              satiated and hungry food consumption
                                        (last measurement) in one comparison
                                        plot
```

## Running

Each script is self-contained and imports `configurations.py` directly, so
run it from the `free_consumption/` folder, e.g.:

```
python water_free_consumption.py
```

None of these scripts depend on each other or need to run in a particular
order.

## Notes

- All mouse data (`WATER_MICE`, `FOOD_MICE`, `SATIATED_MICE`) lives in
  `configurations.py`.
- Statistical tests are one-tailed paired t-tests throughout (except for body weight).
