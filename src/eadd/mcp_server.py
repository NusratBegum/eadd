# SPDX-FileCopyrightText: 2026 Nusrat Begum
# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
"""MCP server: lets an AI assistant (Claude, ChatGPT, Gemini, ...) run EADD on a local CSV file.

Run with `eadd-mcp` (stdio) or `eadd-mcp --http` (streamable HTTP on port 8000).
"""

import sys
from typing import Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from eadd.cli import detect

server = MCPServer("eadd", instructions=(
    "EADD detects when the distribution of numerical features in a data stream changes, without labels. "
    "Give it a CSV file whose rows are in arrival order (oldest first). It needs at least about 1,000 rows. "
    "Each alarm gives the row index, the classifier AUC (0.5 = windows look alike, 1.0 = fully separable), "
    "the p-value and the features that changed most, in percent of the attribution."))


@server.tool()
def detect_drift(csv_path: str, columns: Optional[List[str]] = None, seed: int = 0,
                 reference_window: int = 500, current_window: int = 200, check_every: int = 50) -> Dict:
    """Detect feature drift in a CSV file (header row, one sample per row, oldest first).

    columns: numerical columns to monitor; default all columns (every one must be numeric).
    Returns the alarms, each with the row index t, AUC, p-value, null windows drawn and the top features.
    """
    alarms = detect(csv_path, columns, seed, n_reference_samples=reference_window,
                    n_current_samples=current_window, monitoring_frequency=check_every)
    return {"n_alarms": len(alarms), "alarms": alarms}


def main() -> None:
    server.run(transport="streamable-http" if "--http" in sys.argv else "stdio")


if __name__ == "__main__":
    main()
