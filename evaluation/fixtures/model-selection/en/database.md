# Database schema management

## PostgreSQL concurrent index creation
Run CREATE INDEX CONCURRENTLY to allow normal writes during index construction. It performs multiple table scans and cannot run inside a transaction block.

## Make a column required safely
Add a CHECK constraint with NOT VALID, backfill the old rows, and then run VALIDATE CONSTRAINT. This separates checking existing data from rejecting new invalid rows.
