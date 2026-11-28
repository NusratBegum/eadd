---
name: eadd
description: Detect feature drift (a change in the input data distribution) in tabular data that arrives in order, and find which features changed, with the EADD detector. Use when the user asks whether or when their data, logs, sensor readings or model inputs changed over time, or wants drift monitoring for an ML model without labels.
---

# Detect feature drift with EADD

1. Check the data: a CSV with a header row, rows oldest first, at least about 1,000 rows, numerical columns. If the file has text, date or ID columns, pick the numerical feature columns. If rows are not in time order, sort them first and say so.
2. Run the `detect_drift` tool of the `eadd` MCP server with the CSV path (and `columns` when needed). Without the server, run `uvx --from eadd eadd detect <file> --columns ... --json`.
3. Report to the user:
   - "No drift detected" when there are no alarms, adding that changes smaller than an AUC of 0.7 are not reported.
   - For each alarm: the row where it was raised (the change started before that row, up to a few hundred rows earlier), the AUC, and the top two or three features with their percentages.
   - That the features are where to look, not proof of the cause.
4. Do not claim labelled concept drift or model accuracy loss: EADD only sees the features.

Method in one line: a LightGBM classifier tries to tell a reservoir sample of past rows from the newest 200 rows; if its AUC is at least 0.7 and higher than for earlier windows of the same stream, EADD raises an alarm and ranks features with TreeSHAP.
