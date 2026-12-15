name: trend

on:
  workflow_dispatch:
    inputs:
      fx_spread_bps:
        description: "Assumed forex trading cost in basis points"
        type: string
        default: "1.5"
      crypto_spread_bps:
        description: "Assumed crypto trading cost in basis points"
        type: string
        default: "11"
      carry_drag_pct:
        description: "Yearly cost of holding positions (swap or funding), percent"
        type: string
        default: "1.5"

permissions:
  contents: read

jobs:
  trend:
    runs-on: ubuntu-latest
    timeout-minutes: 30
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

      - name: Test daily trend rules
        env:
          FX_BPS: ${{ inputs.fx_spread_bps }}
          CRYPTO_BPS: ${{ inputs.crypto_spread_bps }}
          DRAG: ${{ inputs.carry_drag_pct }}
        run: python trend_daily.py --fx-spread-bps "$FX_BPS" --crypto-spread-bps "$CRYPTO_BPS" --carry-drag-pct "$DRAG" 2>&1 | tee trend_output.txt

      - name: Upload trend test log
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: trend-report-${{ github.run_id }}
          path: trend_output.txt
          if-no-files-found: warn

      - name: Write results to the run summary
        if: always()
        run: |
          {
            echo "## Daily trend-following results (FX: ${{ inputs.fx_spread_bps }} bps, Crypto: ${{ inputs.crypto_spread_bps }} bps, Carry: ${{ inputs.carry_drag_pct }}%/yr)"
            echo '```'
            if [ -f trend_output.txt ]; then
              if grep -q "==== RESULTS ====" trend_output.txt; then
                sed -n '/==== RESULTS ====/,$p' trend_output.txt
              else
                tail -n 50 trend_output.txt
              fi
            else
              echo "No trend_output.txt generated."
            fi
            echo '```'
          } >> "$GITHUB_STEP_SUMMARY"
