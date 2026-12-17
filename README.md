# Signal or fold: a local gate for Autofit

Advent of TabPFN-4, Door 3 (Impress the Grandmaster). An improvement for Autofit.

[![Watch the video (1 min 53 s)](video/poster.jpg)](https://youtu.be/bpKMBq0dLaU)

Video (1 min 53 s): https://youtu.be/bpKMBq0dLaU (file: [video/door03.mp4](video/door03.mp4))

**Autofit gives each experiment a score on a fold. The gate tests the experiment first, on a laptop, with XGBoost, and tells Autofit to run it or to skip it.** It connects to the approval mode of Autofit, so it needs no change in Autofit.

Measured on four Autofit sessions and two datasets:

- On three finished sessions, the gate skips 20 of 32 experiments. The API quotes 275,606 TabPFN tokens for those 20, of 425,742 for all 32 (65%).
- The experiment that you keep at the end scores the same with TabPFN-4 on rows that no session saw. The difference is inside the interval in all three sessions.
- In one live session, the gate decided 16 experiments with no person in the loop. That session reached the same ROC AUC on new flights with 108,000 tokens as an earlier session without the gate reached with 180,000.
- The first version of the gate made one wrong skip in that live session. I found the cause, corrected it, and I show the two versions below.

![What the gate measured for each column set](gate_decisions.png)

The right panel shows the scripts of the live session, decided again by the corrected gate.

## How it works

```bash
uv pip install --python "$(which autofit-python)" xgboost     # one time

autofit start flights.csv --target late15 --approval --max-iterations 10 \
  --table previous_legs=previous_legs.csv --table-key previous_legs=id \
  --table origin_departures=origin_departures.csv --table-key origin_departures=id \
  --table dest_arrivals=dest_arrivals.csv --table-key dest_arrivals=id \
  --context "One row is a US domestic flight ..."              # each experiment waits for a yes or a no
autofit-python src/autofit_gate.py -s <session> --check "month == 11"
```

The gate uses the Autofit command line interface (`autofit wait`, `autofit approve`, `autofit skip`, `autofit stop`). You do not open Claude Code to start it. With `--approval`, Autofit holds each experiment and gives the path of its `train.py`. For each experiment that waits, the gate does this:

1. **Rebuild the columns.** It runs the `train.py` with `evaluate()` and `get_model()` replaced, so the script gives its feature steps and TabPFN gets no call. Lookup tables work as they do in Autofit.
2. **Use rows that the fold does not score.** It takes the training rows of the Autofit fold only and divides them in two parts: one to fit, one to check. `--check` is a pandas expression for the check rows (for data in time order, the latest rows). The default is a random 25%.
3. **Compare with the parent.** It fits XGBoost on the new columns and on the columns of the experiment that the script builds on (`based_on`). An experiment that the gate skipped is not a parent: the gate goes back to the last approved one.
4. **Decide.** The gain is the difference in ROC AUC on the check rows, with a 95% interval from 300 paired bootstrap samples. If the interval is above zero, the gate sends `autofit approve`. If not, it sends `autofit skip` with the numbers, and the Autofit agent reads that reason.
5. **Do not judge what XGBoost cannot see.** An experiment that changes only TabPFN settings has the same columns as its parent. The gate approves it and says that it did not judge it.

Skipped experiments do not count in the Autofit budget. The gate stops the session after 5 skips in a row (`--patience`), because the agent can continue to write experiments with no end.

`--replay` decides each experiment of a finished session and sends nothing to Autofit.

One decision takes 10 to 25 seconds on a laptop (13,600 to 32,800 rows to fit). One Autofit experiment on these tables costs 12,000 to 15,000 TabPFN tokens.

## Case 1: employee attrition. The columns are noise, and the gate skips them all

Kaggle Playground S6E12. Two Autofit sessions on 50,000 rows, 10 experiments each, one fold of 6,250 rows. One session had no help. The other had my notes, the original dataset as a reference table, and three ideas of mine.

Autofit ranked "pay against peers" first, with +0.00022 ROC AUC on the fold. On 100,000 rows that no session saw, zero column sets of 9 give a gain on TabPFN-4 or XGBoost (table at the end).

The gate, on the same two sessions:

| Session | Experiments after the baseline | Skipped | Tokens of the skipped experiments (API quote) | Experiment that you keep: Autofit, gate | TabPFN-4 on 100,000 new rows, gate minus Autofit |
|---|---|---|---|---|---|
| No help (`edfc58`) | 9 | 7 | 89,510 of 113,566 | pay against peers, no added columns | +0.00006 (-0.00003 to +0.00016) |
| Steered (`676493`) | 9 | 5 | 63,900 of 112,012 | the same experiment (a TabPFN setting) | 0 |

The gate skips all 9 column sets. The largest gain that XGBoost sees is +0.0001, with an interval of -0.0014 to +0.0018. The experiments that the gate approves are the ones that change TabPFN settings, which it does not judge.

## Case 2: flight delays. The columns are signal, and the gate lets them through

40,000 US domestic flights from October to December 2019, with schedule columns only. Three lookup tables hold what is known 2 hours before departure: the earlier legs of the aircraft, the departures from the origin airport, and the arrivals at the destination airport. October and November train. December validates. `src/flights_build.py` builds the tables.

An Autofit session without the gate (`806daf`, 15 experiments, 180,000 tokens) took the fold score from 0.6144 to 0.7978. The gain is real. ROC AUC on 30,000 December flights that the session did not see, with the same 26,674 flights as context:

| Columns | TabPFN-4 | XGBoost |
|---|---|---|
| Schedule only | 0.609 | 0.569 |
| Made by hand (my Door 1 features) | 0.783 | 0.740 |
| Autofit 004, earlier legs of the aircraft | 0.771 | 0.722 |
| Autofit 005, plus the two airports | 0.801 | 0.743 |
| Autofit 006, plus traffic against the usual level | 0.802 | 0.745 |
| Autofit 012, the column set of its best experiment | 0.801 | 0.750 |

The two models confirm the gain, and Autofit is better than my columns made by hand. After experiment 005, TabPFN-4 gains nothing more on new flights. Autofit ran 10 more experiments after that point.

### The gate on that finished session

The gate approves 004 (+0.1416), 005 (+0.0101) and 006 (+0.0084), and skips each column set after 006. It skips 8 of 14 experiments: 122,196 tokens of 200,164.

| | Autofit | With the gate |
|---|---|---|
| Experiment that you keep | 014 (the columns of 012) | 006 |
| TabPFN-4 on 30,000 new flights | 0.80068 | 0.80156 |
| Difference, gate minus Autofit | | +0.00088 (-0.00065 to +0.00246) |

XGBoost does not agree with TabPFN-4 here. On the new flights it scores the 012 columns above the 006 columns by 0.0052 (0.0032 to 0.0074). The model that you deploy is TabPFN-4, and for TabPFN-4 the gate lost nothing.

### Does the gate decide the same as TabPFN-4 on new rows?

These are all the gate decisions that I also measured with TabPFN-4 on rows that no session saw.

| Step | Gate (XGBoost, before the run) | TabPFN-4 on new rows | Agree |
|---|---|---|---|
| Flights: 004 against schedule only | approve, +0.1416 | +0.1619 (+0.1538 to +0.1693) | yes |
| Flights: 005 against 004 | approve, +0.0101 | +0.0302 (+0.0263 to +0.0336) | yes |
| Flights: 006 against 005 | approve, +0.0084 | +0.0003 (-0.0009 to +0.0015) | no: one run with no gain |
| Flights: 012 against 006 | skip, +0.0024 (-0.0012 to +0.0057) | -0.0009 (-0.0024 to +0.0007) | yes |
| Attrition: career ratios | skip, +0.0001 | +0.00006 (-0.00005 to +0.00017) | yes |
| Attrition: pay against peers | skip, -0.0003 | -0.00006 (-0.00015 to +0.00003) | yes |

Five of six agree. The gate sees the large steps and stops the small ones. It does not predict the order of column sets that are within 0.003 of each other on TabPFN-4: across the 8 flight column sets that have a TabPFN-4 score on new flights, the rank correlation between XGBoost and TabPFN-4 is 0.81.

### A live session with the gate on

Session `94f9be`: the same data and setup, a budget of 10 runs, and the gate as the only reviewer. The agent wrote 16 experiments. The gate skipped 7 and approved 9 (4 on signal, 5 not judged). The session used 108,000 tokens, measured on the account.

| | Without the gate (`806daf`) | With the gate (`94f9be`) |
|---|---|---|
| TabPFN runs | 15 | 10 |
| Experiments that the agent wrote | 15 | 16 |
| TabPFN tokens | 180,000 | 108,000 |
| Best fold score | 0.7978 | 0.7969 |
| Columns of the best experiment, TabPFN-4 on 30,000 new flights | 0.80068 | 0.80102 |
| Difference, with the gate minus without | | +0.00034 (-0.00165 to +0.00277) |

With a fixed budget, the gate does not decrease the tokens of a session. It uses the same budget on more ideas, and it stops the session when the ideas stop. The saving in the table comes from the smaller budget, and the result on new flights did not decrease.

### The wrong skip, and the correction

In the live session, the gate skipped experiment 003 (the conditions at the two airports) with +0.0013 (-0.0046 to +0.0076). That was wrong. I scored the skipped script after the session:

- XGBoost on the 30,000 new flights: +0.026 against its parent.
- TabPFN-4 on the 30,000 new flights: 0.80330. That is 0.00229 (0.00075 to 0.00369) above the experiment that the session kept.

The cause was in the gate, not in the idea. The first version selected the number of trees by early stopping on one inner part of the rows. For that column set the stop came after 9 trees, and a model with 9 trees cannot use 82 columns. The corrected gate selects the number of trees from the mean AUC curve of 5 inner folds. It approves experiment 003 with +0.0198 (+0.0146 to +0.0255).

What the correction changes and what it does not:

- On the three finished sessions, the corrected gate makes the same 32 decisions as the first version.
- On the live session, it changes one decision of 16 (experiment 003).
- One decision takes 10 to 25 seconds, and 2 to 4 seconds before.
- I found the error on these sessions and I tested the correction on the same sessions. A session on new data is the test that is missing.

The decisions of the first version are in `transfer/gate/v1/` and in `transfer/gate/94f9be.csv` (the live log). All tables above use the corrected gate, except the live session, which ran with the first version.

## Limits

- Two datasets, four sessions, binary targets, ROC AUC. The gate has no code for regression or for more than two classes.
- The replay uses the scripts that Autofit wrote without the gate. After a skip, the agent writes different experiments, so the replay is not the session that the gate would give.
- The gate cannot judge an experiment that changes only TabPFN settings. It approves those: 14 of the 48 experiments here.
- The gate fits on a part of the training rows (for the flights, October only). A column set that needs more rows to help can fail the test.
- A column set that helps TabPFN-4 and not XGBoost fails the test. I did not see such a case in these sessions.
- The token numbers of the replay are quotes from the API for the fold of each experiment. The 108,000 and 180,000 tokens of the flight sessions are measured.
- TabPFN-4 on new rows: 8 flight column sets and 2 attrition column sets. The other sets have XGBoost only.

## The transfer test behind case 1

Change in ROC AUC against no added columns, with the 95% interval. Bold: the interval does not include zero.

| Column set (session) | TabPFN-4, fold of 6,250 (the Autofit score) | TabPFN-4, 100,000 rows | XGBoost, 100,000 rows |
|---|---|---|---|
| Career ratios (control) | +0.00016 (-0.00025 to +0.00058) | +0.00006 (-0.00005 to +0.00017) | +0.00000 (-0.00043 to +0.00040) |
| + pay against peers (control, ranked first) | +0.00022 (-0.00018 to +0.00063) | -0.00006 (-0.00015 to +0.00003) | +0.00009 (-0.00015 to +0.00032) |
| + strain scores (control) | -0.00038 (-0.00113 to +0.00030) | | **-0.00086 (-0.00130 to -0.00040)** |
| + value counts (control) | -0.00039 (-0.00139 to +0.00063) | | -0.00013 (-0.00048 to +0.00020) |
| + reward gap (control) | +0.00007 (-0.00047 to +0.00061) | | **-0.00023 (-0.00044 to -0.00001)** |
| Logistic-regression score (steered, my idea) | -0.00057 (-0.00163 to +0.00036) | | -0.00002 (-0.00050 to +0.00039) |
| Pairwise products (steered, my idea) | -0.00026 (-0.00085 to +0.00034) | | +0.00015 (-0.00036 to +0.00047) |
| Leave rates from the original data (steered) | -0.00010 (-0.00113 to +0.00077) | | +0.00006 (-0.00020 to +0.00028) |
| Ordered category codes (steered) | **-0.00037 (-0.00073 to -0.00004)** | | +0.00001 (-0.00000 to +0.00003) |

ROC AUC with no added columns: TabPFN-4 0.83421 on the fold and 0.83250 on the 100,000 rows. XGBoost 0.83208 on the 100,000 rows.

What the table shows:

- **On 100,000 rows, zero column sets of 9 help.** XGBoost gets worse with 2 sets. TabPFN-4 does not change with the two sets that Autofit ranked highest.
- **The fold cannot see gains of this size.** The interval on 6,250 rows is ±0.0004 to ±0.0010. The best gain that Autofit reported is +0.00022.
- **An interval on one fold is not sufficient.** With seed 0, the career ratios give TabPFN-4 a gain of +0.00046 on the fold, and the interval (+0.00003 to +0.00088) does not include zero. On 100,000 rows the same model and the same columns give +0.00006.
- **The seed moves the score as much as the columns.** Pay against peers scored +0.00022 in the Autofit session and +0.00001 when I ran it again with seed 0, on the same rows. The baseline was the same in the two runs (0.83421).
- **My steering did not help.** My three ideas scored below the baseline in TabPFN-4 on the fold.

![Gain of each Autofit column set on TabPFN-4 and XGBoost](transfer_gains.png)

My first XGBoost run for this test used a fixed number of trees. With that setting, 5 column sets looked clearly worse. This was an effect of the fixed tree count, not of the columns. The results use a tree count that is selected for each column set. This is the same class of error as the wrong skip above: the tree count of the second model must be correct before its answer means something.

## A new session with the corrected gate

The correction above was checked on the same sessions that showed the error. This section is the test on data that the gate did not see.

**The plan, written before the run** (see the date of this commit):

- Data: US flights from April to June 2019, made by `src/flights_build.py` with the same rules. 40,000 flights, June is the validation fold.
- Autofit with `--approval` and a budget of 8 runs. The corrected gate is the only reviewer and checks on May (`--check "month == 5"`).
- After the session, TabPFN-4 scores two column sets on 30,000 other June flights: the experiment that the session keeps (K), and the skipped experiment with the largest XGBoost gain in the gate log (S).
- The gate fails if S is above K and the 95% interval of the difference (300 paired bootstrap samples) is above zero. That is the form of the wrong skip above. If not, the gate passes.
- I report the result if it passes and if it fails.

**What happened** (session `03a117`).

The live run failed, and the cause was a second error in the gate. In this session the Autofit agent put the `evaluate()` call under `if __name__ == "__main__":`. The gate could not read those scripts. Its rule for a script that it cannot read is "approve", so it approved 6 experiments and judged none (`transfer/gate/03a117_unjudged/`). I paused the session after 7 of 8 runs, corrected the gate (one line), and decided the finished session with `--replay`. Thus this test is a replay on a new session and a new period. It is not a live session, and the plan said live.

| Experiment | Autofit fold (June) | Gate, XGBoost on May | Decision |
|---|---|---|---|
| 002 rotation features | 0.8007 | +0.1264 (+0.1148 to +0.1385) | approve |
| 003 airport conditions | 0.8122 | +0.0145 (+0.0102 to +0.0189) | approve |
| 004 calendar and clock (first for Autofit) | 0.8128 | +0.0015 (-0.0029 to +0.0058) | skip |
| 005 delay norms | 0.8116 | -0.0006 (-0.0035 to +0.0025) | skip |
| 006 rotation context | 0.8126 | +0.0079 (+0.0028 to +0.0127) | approve |
| 007 mark categoricals | 0.8114 | same columns as 004 | skip |

K is 006 and S is 004. On the 30,000 other June flights:

| | TabPFN-4 | XGBoost |
|---|---|---|
| K: 006, kept by the gate | 0.80793 | 0.75576 |
| S: 004, skipped by the gate | 0.80726 | 0.75388 |
| S minus K | -0.00067 (-0.00152 to +0.00012) | -0.00188 (-0.00379 to +0.00013) |

The gate passes: the skipped experiment is not above the kept one. The gate skipped the experiment that Autofit ranked first, and TabPFN-4 on new flights does not put it first.

Two limits. Experiment 006 builds on 004, so its columns include the calendar columns that the gate skipped as a separate step. And the gate skipped 3 of the 6 experiments that ran, but those tokens were used, because the live gate judged nothing.

## Run the example (3 minutes, no account, no tokens)

`example/session/` is a small copy of the flights session `806daf`: 10,000 of the 40,000 flights, the lookup rows that join to them, and the 14 scripts that the Autofit agent wrote. You need Autofit 0.1.2 for `autofit-python`. You do not need a TabPFN login.

```bash
uv pip install --python "$(which autofit-python)" xgboost
autofit-python src/autofit_gate.py -s example/session --replay --check "month == 11" --log example/decisions.csv
```

The gate prints one decision for each script, with the numbers and the reason. `example/decisions.csv` holds the output of my run. With one quarter of the rows, the intervals are wider, and some decisions are different from the decisions on the full session (`transfer/gate/806daf.csv`). The large steps (004 and 005) get the same answer. `example/make_example.py` made the folder from the full session.

## How to run it again

The full results need Autofit 0.1.2 with a TabPFN login and the session folders in `~/.autofit/sessions/`. A new Autofit session on the same data writes new scripts, so the commands below repeat my numbers only from my session folders. The example above is the part that runs with no more files. The attrition case needs the competition files in `data/` (Kaggle rules do not let me include them). The flights case needs the BTS on-time files for October to December 2019 in `data_flights/` (`src/flights_build.py`).

```bash
pip install -r requirements.txt
autofit-python src/autofit_gate.py --demo                                # self-check of the decision rule
autofit-python src/autofit_gate.py -s edfc58 --replay --log transfer/gate/edfc58.csv
autofit-python src/autofit_gate.py -s 806daf --replay --check "month == 11" --log transfer/gate/806daf.csv
autofit-python src/gate_replay.py                                        # tokens and AUC on new rows, writes transfer/gate/replay.csv
python src/gate_plot.py                                                  # writes gate_decisions.png

autofit-python src/transfer_features.py flights                          # rebuild the columns of each experiment (or: attrition)
python src/transfer_models.py flights xgbes                              # XGBoost on the held-out rows
autofit-python src/transfer_tabpfn.py flights baseline 806daf_006_traffic_anomaly   # TabPFN-4, costs tokens
python src/transfer_report.py flights                                    # writes transfer/flights/transfer_gains.csv
```

## Files

| Path | Content |
|---|---|
| `src/autofit_gate.py` | The gate: live mode and `--replay` |
| `src/gate_replay.py`, `src/gate_plot.py` | Tokens and AUC on new rows for finished sessions, and the figure |
| `src/models.py` | XGBoost, used by the gate and by the transfer test |
| `transfer/gate/` | Each decision of the gate, with its numbers and its reason. `v1/` holds the first version |
| `src/transfer_*.py`, `transfer/attrition/`, `transfer/flights/` | The transfer test: each column set on TabPFN-4 and XGBoost, on the fold and on new rows |
| `reports/` | The Autofit report of each of the five sessions |
| `autofit_experiments/` | The scripts that the Autofit agent wrote, and the leaderboard of each session |
| `video/` | Source of the video (Remotion). `python build.py v02 --v2` makes it again from `transfer/gate/` |
| `example/` | A small session that the gate can replay with no account: data, scripts and the decisions of my run |
| `src/flights_build.py` | The flights table and its three lookup tables |
| `src/gbdt_full.py` | The 100,000 held-out attrition rows, and XGBoost on the full table |
