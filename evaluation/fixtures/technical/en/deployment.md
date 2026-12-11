# Deployment runbook

## Drain traffic
Remove the old instance from the load balancer before stopping it. Allow existing requests to finish during the graceful shutdown window.

## Check a rollout
Compare the new version's p95 latency and error rate with the stable version. Roll back a canary if either metric crosses the deployment threshold.
