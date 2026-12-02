#!/usr/bin/env bash
# Compatibility entry point for the archived fixed SearchQA runs.
exec bash "$(dirname "${BASH_SOURCE[0]}")/train_fixed.sh" searchqa "$@"
