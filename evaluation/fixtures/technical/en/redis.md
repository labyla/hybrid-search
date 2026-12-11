# Redis operations

## Cache expiry
Use `EXPIRE` to set a key's TTL. Add random jitter to expiry times so that a large group of keys does not expire together and overload the origin.

## Recover after restart
Enable append-only persistence using `appendonly yes`. Redis replays the append-only file when restarting to recover recent writes.
