name: strategies

on:
  workflow_dispatch:
    inputs:
      crypto_spread_bps:
        description: "Assumed crypto trading cost in basis points"
        type: string
        default: "11"
      fx_spread_bps:
        description: "Assumed forex trading cost in basis points"
        type: string
        default: "1.5"

permissions:
  contents: read

jobs:
  strategies:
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

      - name: Test strategies
        env:
          CRYPTO_BPS: ${{ inputs.crypto_spread_bps }}
          FX_BPS: ${{ inputs.fx_spread_bps }}
        run: python strategies.py --crypto-spread-bps "$CRYPTO_BPS" --fx-spread-bps "$FX_BPS" 2>&1 | tee strategies_output.txt

      - name: Upload strategy test log
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: strategies-report-${{ github.run_id }}
          path: strategies_output.txt
          if-no-files-found: warn

      - name: Write results to the run summary
        if: always()
        run: |
          {
            echo "## Strategy test results (Crypto: ${{ inputs.crypto_spread_bps }} bps, FX: ${{ inputs.fx_spread_bps }} bps)"
            echo '```'
            if [ -f strategies_output.txt ]; then
              if grep -q "==== RESULTS ====" strategies_output.txt; then
                sed -n '/==== RESULTS ====/,$p' strategies_output.txt
              else
                tail -n 50 strategies_output.txt
              fi
            else
              echo "No strategies_output.txt generated."
            fi
            echo '```'
          } >> "$GITHUB_STEP_SUMMARY"
