name: backtest

on:
  workflow_dispatch:
    inputs:
      group:
        description: "Which markets to test"
        type: choice
        options:
          - all
          - forex
          - crypto
        default: all
      mode:
        description: "Strategy mode profile"
        type: choice
        options:
          - all
          - scalping
          - intraday
          - selective
          - adaptive
        default: intraday
      cost_atr:
        description: "Spread + slippage cost in ATR units (e.g. 0.15)"
        type: string
        default: "0.15"

permissions:
  contents: read

jobs:
  backtest:
    runs-on: ubuntu-latest
    timeout-minutes: 45
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.12
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: "pip"

      - name: Install dependencies
        run: pip install --upgrade pip && pip install -r requirements.txt

      - name: Run cost-adjusted backtest
        env:
          GROUP: ${{ inputs.group }}
          MODE: ${{ inputs.mode }}
          COST_ATR: ${{ inputs.cost_atr }}
        run: |
          ARGS="--mode $MODE --cost-atr $COST_ATR"
          if [ "$GROUP" != "all" ]; then
            ARGS="$ARGS --only $GROUP"
          fi
          python backtest.py $ARGS 2>&1 | tee backtest_output.txt

      - name: Run Monte Carlo risk simulation
        env:
          GROUP: ${{ inputs.group }}
          MODE: ${{ inputs.mode }}
        run: |
          : > montecarlo_output.txt
          for S in "TREND_PULLBACK" "BREAKOUT" "SR_REJECTION"; do
            {
              echo "=== Setup: $S | Group: $GROUP | Mode: $MODE ==="
              python montecarlo.py --setup "$S" --sims 5000
              echo
            } | tee -a montecarlo_output.txt
          done

      - name: Upload backtest and Monte Carlo logs
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: backtest-report-${{ github.run_id }}
          path: |
            backtest_output.txt
            montecarlo_output.txt
          if-no-files-found: warn

      - name: Write results to the run summary
        if: always()
        run: |
          {
            echo "## Backtest results (Group: ${{ inputs.group }}, Mode: ${{ inputs.mode }}, Cost: ${{ inputs.cost_atr }} ATR)"
            echo '```'
            tail -n 40 backtest_output.txt 2>/dev/null || echo "No backtest output generated."
            echo '```'
            echo "## Risk check (risking 1% per trade, 100 trades per simulated run)"
            echo '```'
            cat montecarlo_output.txt 2>/dev/null || echo "No Monte Carlo output generated."
            echo '```'
          } >> "$GITHUB_STEP_SUMMARY"
