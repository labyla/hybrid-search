# Python performance diagnostics

## Inspect growing allocations
Start tracemalloc before the workload, capture two snapshots under comparable conditions, and compare them by traceback. Increasing retained allocations can point to references that outlive a request.

## Keep an asynchronous loop responsive
Move blocking disk reads to a worker using asyncio.to_thread. Measure the delay of an event-loop heartbeat while the workload is running.
