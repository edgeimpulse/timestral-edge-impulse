#!/bin/sh
# The build context is this folder, so vendor `timestral` (the upstream clone, $TIMESTRAL_DIR, default
# <repo>/timestral) and `timestral_encoder` (this repo) into it for the push.
set -e
cd "$(dirname "$0")"
ROOT=../..
rm -rf timestral timestral_encoder
cp -r "${TIMESTRAL_DIR:-$ROOT/timestral}/src/timestral" timestral
cp -r "$ROOT/src/timestral_encoder" timestral_encoder
trap 'rm -rf timestral timestral_encoder' EXIT
edge-impulse-blocks push "$@"
