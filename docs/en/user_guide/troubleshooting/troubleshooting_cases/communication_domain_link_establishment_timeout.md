# Communicator Link Establishment Timeout

## Symptom

Keyword "**Socket Timeout**"

![Screenshot of the Socket Timeout error information printed in the training log, indicating that the communicator link establishment timed out](../../../figures/socket_timeout.png)

## Cause Analysis

During multi-card model training, a communicator link establishment timeout error occurs. Possible causes:

- The network between card 0 and other cards is abnormal, and other cards report a wait timeout error.
- Card 0 exits abnormally, and other cards report a wait timeout error.
- Card 0 establishes the communicator link more slowly than other cards, and other cards report a wait timeout error.

## Solution

1. Check the network status between card 0 and other cards.
2. Check whether card 0 has exited abnormally.
3. Check whether card 0 is slow in establishing the communicator link.
