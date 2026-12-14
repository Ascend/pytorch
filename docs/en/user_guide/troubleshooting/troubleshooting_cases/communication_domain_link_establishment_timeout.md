# Communicator Link Establishment Timeout

## Symptom

Keyword "**Socket Timeout**"

![Screenshot of the Socket Timeout error message printed in the training log, indicating that the communicator link establishment timed out](../../../figures/socket_timeout.png)

## Cause Analysis

During multi-device model training, the communicator link establishment times out and an error is reported. Possible causes:

- The network between device 0 and other devices is abnormal, and other devices report an error after the wait times out.
- Device 0 exits abnormally, and other devices report an error after the wait times out.
- Device 0 is slower than other devices in establishing the communicator, and other devices report an error after the wait times out.

## Solution

1. Check the network between device 0 and other devices.
2. Check whether device 0 has exited abnormally.
3. Check whether device 0 is slow in establishing the communicator.
