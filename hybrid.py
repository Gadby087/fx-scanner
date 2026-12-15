name: hybrid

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

permissions:
  contents: read

jobs:
  hybrid:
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

      - name: Test hybrid rules
        env:
          FX_BPS: ${{ inputs.fx_spread_bps }}
          CRYPTO_BPS: ${{ inputs.crypto_spread_bps }}
        run: python hybrid.py --fx-spread-bps "$FX_BPS" --crypto-spread-bps "$CRYPTO_BPS" 2>&1 | tee hybrid_output.txt

      - name: Upload hybrid test log
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: hybrid-report-${{ github.run_id }}
          path: hybrid_output.txt
          if-no-files-found: warn

      - name: Write results to the run summary
        if: always()
        run: |
          {
            echo "## Hybrid test results (FX: ${{ inputs.fx_spread_bps }} bps, Crypto: ${{ inputs.crypto_spread_bps }} bps)"
            echo '```'
            if [ -f hybrid_output.txt ]; then
              if grep -q "==== RESULTS ====" hybrid_output.txt; then
                sed -n '/==== RESULTS ====/,$p' hybrid_output.txt
              else
                tail -n 50 hybrid_output.txt
              fi
            else
              echo "No hybrid_output.txt generated."
            fi
            echo '```'
          } >> "$GITHUB_STEP_SUMMARY"
