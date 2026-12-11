# Network troubleshooting

## Stale upstream addresses
Set a bounded DNS cache TTL and verify the host resolver after a backend address change. Existing keep-alive connections can continue to reach the old address until they close.

## Trace a dropped connection
Run tcpdump on both ends and compare SYN and SYN-ACK packets. If the handshake only reaches one side, investigate intermediate firewalls and asymmetric routing.
