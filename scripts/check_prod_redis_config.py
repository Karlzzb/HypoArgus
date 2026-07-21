"""Read-only Structured Redis connectivity check (never writes or deletes keys)."""

from __future__ import annotations

import asyncio

from infra.structured_snapshot_redis import StructuredSnapshotRepository


async def _main() -> None:
    repository = StructuredSnapshotRepository.from_env()
    if repository is None:
        raise SystemExit("HYPOARGUS_REDIS_HOST is not configured")
    try:
        if not await repository.ping():
            raise SystemExit("Redis PING returned false")
        print(
            "Redis PING OK "
            f"({repository.config.host}:{repository.config.port}/"
            f"{repository.config.database}); no data written"
        )
    finally:
        await repository.aclose()


if __name__ == "__main__":
    asyncio.run(_main())
