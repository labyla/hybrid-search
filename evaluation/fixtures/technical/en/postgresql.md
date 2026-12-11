# PostgreSQL operations

## Cancel runaway statements
Set `statement_timeout` for the application role to cancel SQL statements that run too long. A timed-out statement is cancelled without terminating the PostgreSQL server.

## Transaction lock waits
Use `lock_timeout` to cap the time a transaction waits for a row or table lock. To investigate blocking sessions, inspect `pg_locks` and `pg_stat_activity`.
