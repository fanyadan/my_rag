#!/bin/sh
# This helper hardcodes the current four RAG sync cron job IDs.
# If those cron jobs are deleted and recreated later, update the IDs in this
# file so pause/resume/run/remove keep targeting the correct jobs.

set -eu

SCRIPT_NAME=$(basename "$0")

job_specs() {
  cat <<'EOF'
main 640c5671-350c-48d0-bcf3-43000d9d3b51 rag-sync-main
news fc1698a6-b973-4bff-8a07-b82c3bc8c5b1 rag-sync-news
social f3c8ff41-8047-4db6-ae77-aa97dfd8b9a1 rag-sync-social
stock af079e52-0519-483d-8961-21dd46232819 rag-sync-stock
EOF
}

usage() {
  cat <<EOF
Usage: ./$SCRIPT_NAME <command>

Commands:
  ids        Show the known RAG sync cron job ids
  list       Show the known job ids, then run 'openclaw cron list --all'
  pause      Disable all four RAG sync cron jobs
  resume     Enable all four RAG sync cron jobs
  run        Enqueue all four RAG sync cron jobs now
  run-wait   Run all four RAG sync cron jobs now and wait for each final result
  remove     Remove all four RAG sync cron jobs
  help       Show this help text

Examples:
  ./$SCRIPT_NAME pause
  ./$SCRIPT_NAME resume
  ./$SCRIPT_NAME run
  ./$SCRIPT_NAME run-wait
EOF
}

print_ids() {
  echo "Known RAG sync cron jobs:"
  while read -r domain job_id job_name; do
    echo "  $domain  $job_name  $job_id"
  done <<EOF
$(job_specs)
EOF
}

run_openclaw_for_all() {
  action=$1
  extra_arg=${2-}

  while read -r domain job_id job_name; do
    echo "[$domain] openclaw cron $action $job_id${extra_arg:+ $extra_arg}"
    if [ -n "$extra_arg" ]; then
      openclaw cron "$action" "$job_id" "$extra_arg"
    else
      openclaw cron "$action" "$job_id"
    fi
  done <<EOF
$(job_specs)
EOF
}

command=${1-help}

case "$command" in
  ids)
    print_ids
    ;;
  list)
    print_ids
    echo
    openclaw cron list --all
    ;;
  pause)
    run_openclaw_for_all disable
    ;;
  resume)
    run_openclaw_for_all enable
    ;;
  run)
    run_openclaw_for_all run
    ;;
  run-wait)
    run_openclaw_for_all run --expect-final
    ;;
  remove)
    run_openclaw_for_all rm
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $command" >&2
    echo >&2
    usage >&2
    exit 1
    ;;
esac
