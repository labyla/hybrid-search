# Build and dependency troubleshooting

## Reproducible dependency resolution
Commit the uv.lock file and run uv sync --locked in CI. The build fails if changes to dependency declarations require regenerating the lock.

## Keep the CI dependency cache correct
Key the cache by operating system, Python version and the lockfile digest. Restore equivalent dependencies across runs while avoiding artifacts from incompatible environments.
