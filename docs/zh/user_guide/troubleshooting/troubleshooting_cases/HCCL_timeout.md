# HCCL超时

## 问题现象描述

出现错误码**EI0002**时，可查看以下日志片段中的超时提示和异常类型。

```text
EI0002: ... The wait execution of the Notify register times out. ...
there are(is) 1 abnormal device(s):
    Cluster Exception Location[IP/ID]:[192.0.2.10/1], ... ExceptionType:[Heartbeat Lost Occurred], Possible Reason:1. Process has exited, 2. Network Disconnected
```

## 原因分析

本例中，日志中的`Heartbeat Lost Occurred`表示心跳丢失。请结合异常设备标识，排查相关进程是否已退出或通信链路是否中断。

## 解决措施

根据错误码EI0002，可参见《HCCL集合通信库用户指南》中的“[执行通信操作超时（EI0002）](https://gitcode.com/cann/hcomm/blob/9.2.0/docs/zh/error_codes/EI0002-Communication_Error_Timeout.md)”章节进行故障处理。
