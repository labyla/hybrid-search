# Container operations

## Eviction from a full node
Set ephemeral-storage requests and limits for workloads that write to the container filesystem. When image storage or logs fill a node, kubelet reports DiskPressure and may evict pods.

## Startup probes
A startupProbe gives a slow process time to finish its initialization. Kubernetes delays readiness and liveness probes until the startup check succeeds.
