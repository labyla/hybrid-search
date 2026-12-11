# Queue operations

## Work not yet acknowledged
The visibility timeout controls when a task becomes available to another worker. Extend it while a long operation is healthy to avoid two workers processing the same message.

## Stop accepting new work
For a graceful consumer shutdown, pause reads and let in-flight messages finish. Acknowledge completed work before closing the connection.
