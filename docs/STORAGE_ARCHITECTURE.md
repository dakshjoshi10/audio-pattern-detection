# Private Storage Architecture

Implemented in [backend/storage_backend.py](file:///Users/dakshjoshi/Desktop/PROJECT-2/backend/storage_backend.py).

- **Local Development Storage (`LocalPrivateStorage`):**
  - Stores uploaded originals (`original/`), stems (`stems/`), reports (`reports/`), and subtitles (`subtitles/`) under per-user namespaces (`data/private_storage/users/<owner_id>/<category>/<random>.<ext>`).
  - Enforces `Path.resolve().is_relative_to(owner_dir)` so directory traversal and cross-user reads fail with `StorageSecurityError`.
  - Never exposes host OS filesystem paths in API payloads or downloadable JSON/CSV/PDF/Excel reports.
- **Per-User Quota & SHA-256 Deduplication:** Enforces `USER_STORAGE_QUOTA_MB` (`500 MB` default) and detects duplicate SHA-256 uploads strictly within the same `owner_id` without revealing whether any other user uploaded the file.
- **S3-Compatible Interface (`S3PrivateStorageStub`):** Defines the private-bucket object-storage contract for future cloud storage without public-by-default ACLs.
