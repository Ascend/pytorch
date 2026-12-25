# HCCL Timeout

## Symptom

When error code **EI0002** occurs, view the timeout prompt and exception type in the following log snippet.

```text
EI0002: ... The wait execution of the Notify register times out. ...
there are(is) 1 abnormal device(s):
    Cluster Exception Location[IP/ID]:[192.0.2.10/1], ... ExceptionType:[Heartbeat Lost Occurred], Possible Reason:1. Process has exited, 2. Network Disconnected
```

## Cause Analysis

In this example, `Heartbeat Lost Occurred` in the log indicates heartbeat loss. Based on the abnormal device identifier, check whether the related process has exited or the communication link is interrupted.

## Solution

According to error code EI0002, see the "[Communication Operation Timeout (EI0002)](https://gitcode.com/cann/hcomm/blob/9.2.0/docs/en/error_codes/EI0002-Communication_Error_Timeout.md)" section in *HCCL Communication Library User Guide* for troubleshooting.
