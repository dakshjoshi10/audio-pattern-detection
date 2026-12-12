# Background Processing & Resource-Aware AI Workers

Implemented via **Redis 8** + **Celery 5.7** ([backend/celery_app.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/celery_app.py), [backend/tasks.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/tasks.py), [backend/worker_subprocess.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/worker_subprocess.py)).

1. **Zero Binary Audio in Redis:** Task messages carry ONLY `job_id` UUID strings. Workers fetch file paths via PostgreSQL metadata + private storage and persist authoritative status transitions (`queued -> running -> completed | partially_completed | failed | cancellation_requested -> cancelled`) back to PostgreSQL.
2. **Conservative Memory Concurrency:** Workers run with `--concurrency=1`, `worker_prefetch_multiplier=1`, `task_acks_late=True`, and `worker_max_tasks_per_child=12`.
3. **Isolated Subprocess Child Execution (`WORKER_ISOLATE_HEAVY_MODELS=true`):** Heavy neural stages (`HDemucs`, `Faster-Whisper`, `NLLB-200`, `local_advanced` `CLAP`) execute inside a short-lived Python child process (`python -m backend.worker_subprocess`) so PyTorch/CTranslate2 native memory arenas return completely to the OS when the task ends.
4. **Cooperative Cancellation, Idempotency & Retries:** Skips terminal jobs cleanly (`idempotent_skip`), honors cancellation before and after heavy stages (deleting staged stems on cancel), limits per-user active queues, and supports manual retries (`retry_count` tracked).
