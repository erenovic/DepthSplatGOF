#!/bin/bash

# Function to parse arguments and set variables in the calling script
parse_args() {
  N_CTXT_VIEWS=2
  MODEL_DIR="./outputs/2024-11-12/14-46-23"
  ITER=190000
  SET_ID="set0"

  while [[ "$#" -gt 0 ]]; do
    case "$1" in
      -n|--n_ctxt_views) N_CTXT_VIEWS="$2"; shift 2 ;;
      -m|--model_dir) MODEL_DIR="$2"; shift 2 ;;
      -i|--iter) ITER="$2"; shift 2 ;;
      -s|--scene) SCENE="$2"; shift 2 ;;
      -t|--set_id) SET_ID="$2"; shift 2 ;;
      -h|--help)
        echo "Usage: $0 [-n N_CTXT_VIEWS] [-m MODEL_DIR] [-i ITER]"
        exit 0
        ;;
      *)
        echo "Unknown option: $1" >&2
        exit 1
        ;;
    esac
  done

  # Export to make variables accessible in the calling script
  export N_CTXT_VIEWS MODEL_DIR ITER SCENE
}