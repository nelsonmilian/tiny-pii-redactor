#!/usr/bin/env bash
# Fetch quantized tiny-pii-redactor model packages from Hugging Face
# (https://huggingface.co/nmilian/tiny-pii-redactor-7m) with SHA-256 verification.
#
# Usage:
#   ./scripts/fetch-model.sh                  # default 6.69 MB model -> dist/model
#   ./scripts/fetch-model.sh lossless-9m      # 8.72 MB lossless model -> dist/model-lossless-9m
#   ./scripts/fetch-model.sh ultra-5mb        # 5.44 MB ultra model -> dist/model-ultra-5mb
#   ./scripts/fetch-model.sh all              # all three variants
#   ./scripts/fetch-model.sh default /tmp/m   # custom output directory

set -euo pipefail

BASE_URL="${HF_BASE_URL:-https://huggingface.co/nmilian/tiny-pii-redactor-7m/resolve/main}"
VARIANT="${1:-default}"
CUSTOM_DIR="${2:-}"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "error: need sha256sum or shasum to verify downloads" >&2
    exit 1
  fi
}

fetch_file() {
  local remote="$1"
  local dest="$2"
  local expected="$3"

  if [ -f "$dest" ] && [ "$(sha256_file "$dest")" = "$expected" ]; then
    echo "  ok (cached)  $dest"
    return 0
  fi

  local tmp="${dest}.tmp.$$"
  curl -fsSL --retry 3 "${BASE_URL}/${remote}" -o "$tmp"
  local got
  got="$(sha256_file "$tmp")"
  if [ "$got" != "$expected" ]; then
    rm -f "$tmp"
    echo "error: SHA-256 mismatch for ${remote}" >&2
    echo "  expected: ${expected}" >&2
    echo "  got:      ${got}" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "  downloaded   $dest"
}

fetch_variant() {
  local name="$1"
  local out_dir="$2"
  mkdir -p "$out_dir"
  echo "Fetching variant '${name}' -> ${out_dir}"
  case "$name" in
    default)
      fetch_file "config.json"       "${out_dir}/config.json"       "bf0bec67a1c8b125f901db7a50bbefcb813f6db168d824390f92133b1cd2db3d"
      fetch_file "model.safetensors" "${out_dir}/model.safetensors" "bb22916f52ce179ae83c0cc6a530cc74498ff3b172c0d5309e21308c1d3e3957"
      fetch_file "tokenizer.json"    "${out_dir}/tokenizer.json"    "9e09ceaee35cf6b37db0d0821c67ea49522e05661bf2e8cc054d380078d5d560"
      ;;
    lossless-9m)
      fetch_file "lossless-9m/config.json"       "${out_dir}/config.json"       "534ee0dc39fdc970ee6dde0ed1465100138d7a496713234596062d2c10782dec"
      fetch_file "lossless-9m/model.safetensors" "${out_dir}/model.safetensors" "2f669706bdf803f3c393cf7fbae9c73d3079c7dc8bd5ae832e0de52c8ac7683d"
      fetch_file "lossless-9m/tokenizer.json"    "${out_dir}/tokenizer.json"    "ec50930eb779c5ab3403327bfaec5b17f8085ff60592b90cb9a2073f8f1b173a"
      ;;
    ultra-5mb)
      fetch_file "ultra-5mb/config.json"       "${out_dir}/config.json"       "0b32c9b4bbd875dbd88686b1da1a4ae1553f807e912ff2e862aefd8932fae356"
      fetch_file "ultra-5mb/model.safetensors" "${out_dir}/model.safetensors" "050ff9b34bd270c8d3f3cf0b56f3f9e06d33ccc19f593fbe63c62cbde13b7c12"
      fetch_file "ultra-5mb/tokenizer.json"    "${out_dir}/tokenizer.json"    "9e09ceaee35cf6b37db0d0821c67ea49522e05661bf2e8cc054d380078d5d560"
      ;;
    *)
      echo "Usage: $0 [default|lossless-9m|ultra-5mb|all] [output_dir]" >&2
      exit 1
      ;;
  esac
}

case "$VARIANT" in
  default)     fetch_variant default     "${CUSTOM_DIR:-dist/model}" ;;
  lossless-9m) fetch_variant lossless-9m "${CUSTOM_DIR:-dist/model-lossless-9m}" ;;
  ultra-5mb)   fetch_variant ultra-5mb   "${CUSTOM_DIR:-dist/model-ultra-5mb}" ;;
  all)
    fetch_variant default     "dist/model"
    fetch_variant lossless-9m "dist/model-lossless-9m"
    fetch_variant ultra-5mb   "dist/model-ultra-5mb"
    ;;
  *)
    echo "Usage: $0 [default|lossless-9m|ultra-5mb|all] [output_dir]" >&2
    exit 1
    ;;
esac
