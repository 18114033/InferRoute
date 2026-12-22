#!/bin/zsh
set -e
cd "$(dirname "$0")"
echo "This runs locally and does not save your API key."
read -s "OPENAI_API_KEY?Paste your replacement OpenAI API key, then press Enter: "
export OPENAI_API_KEY
echo
echo "Running InferRoute benchmark..."
python3 -m inferroute.cli openai-benchmark \
  --queries examples/queries.jsonl \
  --trials 3 \
  --output reports/openai-real
echo
echo "Finished. Report files: reports/openai-real.json and reports/openai-real.md"
read "REPLY?Press Enter to close this window..."
