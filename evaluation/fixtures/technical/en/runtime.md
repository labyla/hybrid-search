# Service runtime

## Repair exhausted connection pools
Set an acquisition timeout and cap the number of open connections. Confirm that each request returns its connection to the pool even when processing fails.

## Smooth client retries
Use exponential backoff with randomized delay for retryable failures. Honor `Retry-After` on HTTP 429 responses and bound the number of retries.
