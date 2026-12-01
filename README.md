# EADD: Enhanced Adversarial Drift Detection

[![CI](https://github.com/NusratBegum/eadd/actions/workflows/ci.yml/badge.svg)](https://github.com/NusratBegum/eadd/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/IEEE-JCSSE%202026-00629B)](https://ieeexplore.ieee.org/document/11596765)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB)](pyproject.toml)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial-lightgrey)](LICENSE)

EADD flags changes in a model’s input data and ranks the features that distinguish recent observations from the reference, without needing outcome labels.

**[Live demo](https://eadd-demo.vercel.app)** · **[Paper (IEEE JCSSE 2026)](https://ieeexplore.ieee.org/document/11596765)** · **[Thesis experiments](https://github.com/NusratBegum/unsupervised-concept-drift-detection)**

![EADD demo: classifier AUC over a stream, with the alarm after the drift starts](docs/demo.png)

This package is the detector of my M.Sc. thesis, *Enhanced Adversarial Drift Detection for MLOps Feature Monitoring* (Faculty of ICT, Mahidol University, 2026), with the settings of its final evaluation. A test in `tests/` checks that it raises the same alarms as the thesis code.

## Install

```bash
pip install "eadd @ git+https://github.com/NusratBegum/eadd"
# Include the MCP server for AI assistants
pip install "eadd[mcp] @ git+https://github.com/NusratBegum/eadd"
```

## Use it

**Command line.** The CSV file has a header row and one sample per row, oldest first.

```bash
eadd demo gradual                                  # synthetic stream, drift from sample 3,000
eadd detect data.csv                               # every column must be numeric
eadd detect data.csv --columns age income --json   # chosen columns, one JSON object per alarm
```

```
drift at row 3799: AUC 0.71, p = 0.017; features: f1 38%, f0 31%, f2 11%, f4 10%, f3 10%
```

**Python.**

```python
from eadd import EADD

detector = EADD(seed=0)
for row in stream:                      # row: {"feature_name": value, ...}
    if detector.update(row):
        report = detector.get_last_report()
        print(report["t"], report["auc"], report["p_value"], report["features"])
```

`get_last_report()` gives the sample index `t`, the AUC, the p-value, the number of null windows drawn and each feature's share of the attribution in percent, largest first.

## How it works

![EADD pipeline](docs/pipeline.png)

Every 50 samples, EADD compares a **reference window** (500 samples) with the **current window** (the newest 200):

1. **Classifier two-sample test (C2ST).** A LightGBM classifier tries to tell the two windows apart. Its 5-fold out-of-fold AUC is the test statistic: 0.5 means the windows look alike, 1.0 means they are fully separable. Only an AUC of at least 0.7 is tested.
2. **Reservoir reference.** The reference is a uniform sample of every sample since the last alarm (Algorithm R), not the samples just before the current window. A sliding reference moves along with gradual or incremental drift and stops seeing it; the reservoir does not.
3. **History null and sequential stopping (ASPT).** The AUC is compared with the AUCs of earlier 200-sample windows of the same stream against the same reference. These null windows carry the stream's normal variation, such as autocorrelation, which shuffling the window labels would destroy. The test stops drawing null windows as soon as the decision is clear: after 59 draws with no exceedance it rejects; it accepts early when too many draws exceed the observed AUC.
4. **TreeSHAP ranking.** After an alarm, TreeSHAP ranks the features that separate the two windows, so the alarm says where to look. The current window then becomes the new reference.

EADD works on **multivariate tabular streams**: rows of numerical features that arrive in order, without labels. It uses the order only to form the windows and the null windows; it does not model the stream as a time series. Univariate streams and raw images or text were not evaluated.

## Results from the thesis

Final evaluation on 34 streams (21 with drift, the others without drift, 6 of them autocorrelated), 10 seeds each, against D3 and D3-LightGBM, a sliding-reference C2ST with the same classifier:

| | EADD | D3-LightGBM | D3 |
|---|---|---|---|
| Recall, gradual or incremental drift (14 streams) | **1.00** | 0.53 | 0.48 |
| Mean time to detection, gradual or incremental (samples) | **443** | 879 | 1,008 |
| Mean time to detection, abrupt drift (samples) | **115** | 122 | 127 |
| False alarms per 10,000 samples, autocorrelated streams without drift | **5.59** | 19.50 | 18.53 |

- Sequential stopping drew 51.9 null windows per test instead of 162.6 (68% fewer) with equivalent detections.
- The top-ranked feature was a truly drifting one in 98.4% of detections (precision@k 0.75 against 0.31 by chance).
- On gradual and incremental streams, CVM-Online and LSDD-Online detected changes sooner on average (224 and 365 samples) than EADD (443). MMD-Online took 463 samples. The three online detectors raised 6.88–9.88 false alarms per drift stream compared with 1.52 for EADD.
- The AUC gate of 0.7 sets a floor on the size of change EADD can see; very small shifts are missed.

## Use EADD from an AI assistant

EADD ships an [MCP](https://modelcontextprotocol.io) server with one tool, `detect_drift(csv_path, columns?)`. Any assistant that supports MCP can call it on a file on your computer.

**Claude Code**: install the plugin (MCP server and skill together):

```
/plugin marketplace add NusratBegum/eadd
/plugin install eadd@eadd
```

**Claude Desktop, Cursor, Gemini CLI, and other MCP clients**: add this to the client's MCP settings (`mcpServers`):

```json
{ "mcpServers": { "eadd": { "command": "uvx", "args": ["--from", "eadd[mcp] @ git+https://github.com/NusratBegum/eadd", "eadd-mcp"] } } }
```

**ChatGPT and other clients that need a remote server**: run `eadd-mcp --http` (streamable HTTP on port 8000) where your data lives, and add its URL as a connector.

For assistants without MCP, [`llms.txt`](llms.txt) describes the package for language models, and [`AGENTS.md`](AGENTS.md) tells coding agents how to work in this repository.

## Development

```bash
uv sync                          # creates .venv with the dev tools
uv run pytest                    # about a minute
uv run python examples/build_demo.py   # rebuilds demo/data.json
python -m http.server -d demo 8000     # view the demo locally
```

| Path | What it is |
|---|---|
| `src/eadd/detector.py` | The detector |
| `src/eadd/cli.py` | The `eadd` command |
| `src/eadd/mcp_server.py` | The `eadd-mcp` server |
| `src/eadd/synthetic.py` | Stable, abrupt, gradual, incremental and recurring test streams |
| `skills/eadd/SKILL.md`, `.claude-plugin/` | Claude skill and plugin |
| `demo/` | Static web demo, deployed on Vercel |

## Citation

```bibtex
@inproceedings{begum2026eadd,
  author    = {Begum, Nusrat and Yamchote, Phaphontee and Amornbunchornvej, Chainarong and Noraset, Thanapon},
  title     = {Enhanced Adversarial Drift Detection for MLOps Feature Monitoring},
  booktitle = {Proc. 23rd International Joint Conference on Computer Science and Software Engineering (JCSSE)},
  publisher = {IEEE},
  year      = {2026},
  url       = {https://ieeexplore.ieee.org/document/11596765}
}
```

## License

[PolyForm Noncommercial 1.0.0](LICENSE): free for research, teaching and personal use. For commercial use, open an issue to get in touch.

## Credits

Built by [Nusrat Begum](https://nusratbegum.dev) ([GitHub](https://github.com/NusratBegum)), M.Sc. student at the Faculty of ICT, Mahidol University, advised by Asst. Prof. Thanapon Noraset. The JCSSE 2026 paper is joint work with Phaphontee Yamchote, Chainarong Amornbunchornvej and Thanapon Noraset. EADD builds on D3 (Gözüaçık et al., 2019), the classifier two-sample test (Lopez-Paz and Oquab, 2017), LightGBM and SHAP; the thesis benchmark uses the detectors and streams of [Lukats et al. (2024)](https://github.com/DFKI-NI/unsupervised-concept-drift-detection).
