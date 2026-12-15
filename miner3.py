name: miner3

on:
  workflow_dispatch:
    inputs:
      tool:
        description: "Which tester to run on OANDA quotes"
        type: choice
        options:
          - miner
          - strategies
          - hybrid
        default: miner
      days:
        description: "Days of hourly history to load"
        default: "1100"
      horizons:
        description: "Hours to hold each trade (miner only), comma separated"
        default: "2,4"

permissions:
  contents: read

jobs:
  miner3:
    runs-on: ubuntu-latest
    timeout-minutes: 120
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip

      - run: pip install -r requirements.txt scikit-learn

      - name: Run tester on OANDA quotes
        env:
          OANDA_TOKEN: ${{ secrets.OANDA_TOKEN }}
          TOOL: ${{ inputs.tool }}
          DAYS: ${{ inputs.days }}
          HORIZONS: ${{ inputs.horizons }}
        run: |
          set -o pipefail
          ARGS=""
          if [ "$TOOL" = "miner" ]; then ARGS="--horizons $HORIZONS"; fi
          python miner3.py --tool "$TOOL" --days "$DAYS" $ARGS 2>&1 | tee miner3_output.txt

      - name: Write results to the run summary
        run: |
          {
            echo "## OANDA-quote results"
            echo '```'
            grep -E "^Measured" miner3_output.txt || true
            sed -n '/==== RESULTS ====/,$p' miner3_output.txt
            echo '```'
          } >> "$GITHUB_STEP_SUMMARY"
