#!/bin/zsh
set -e
cd "$(dirname "$0")"
echo "This runs locally and does not save your API key."
read -s "OPENAI_API_KEY?Paste your replacement OpenAI API key, then press Enter: "
export OPENAI_API_KEY
echo
echo "Running real-model QA regression..."
python3 -m inferroute.cli configured-evaluate \
  --config examples/inferroute.openai-qa.json \
  --dataset examples/inferroute-qa-real.jsonl \
  --warmups 1 \
  --output reports/openai-qa.json
echo
echo "Finished. Report: reports/openai-qa.json"
read "REPLY?Press Enter to close this window..."
