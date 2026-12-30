# Ascend C 头文件依赖

`asc-devkit` 通过 gitlink 固定到 CANN asc-devkit v9.2.0（`a63d5261c7c8077a0081e867f43a0e884fec066b`）。
现有的 setup.py 子模块准备通过 `.gitmodules` 发现它。

对称内存 ASC 编译使用此源码树的 `include/` 和 `impl/` 目录，无需配置 devkit 顶层项目或获取其嵌套的构建依赖。
其 Python tiling 生成器将 `kernel_tiling/kernel_tiling.h` 写入主构建的 `symm_mem/generated/` 目录；源头文件和生成器输入参与增量重建。
该检出位于 `acl_src` 之外，generate_code.sh 会清理 `acl_src`。

ACL 头文件和仅链接的 `libascendcl.so` 从主构建复用：`generate_code.sh` 暂存运行时头文件，然后 GE 头文件优先；`third_party/acl/libs/build_stub.sh` 在 CMake 之前构建桩。
运行时执行需要真实的 CANN 库，而非这些桩。
kernel 对象直接链接到 `libtorch_npu.so` 中，使用主构建的 ACL 链接。
编译器生成的主机代码还需要 `libascendc_runtime.a` 及其 CANN 运行时库。
这些被显式链接到主目标中；普通的 C++ 链接器不会提供 BiSheng 的隐式链接依赖。

BiSheng 的选择顺序为 CMake `BISHENG`、环境变量 `BISHENG`，然后是 SDK 提示 / PATH 发现。
`ASCEND_HOME_PATH` 用于为运行时库以及编译器发现选择匹配的 CANN toolkit。
如果未设置，则相对于解析出的编译器安装目录（`bin/`、`tools/bisheng_compiler/bin/` 或 `compiler/ccec_compiler/bin/`）定位运行时。
启用 kernel 构建时，如果这些库缺失，配置阶段会失败。
BiSheng 安装、受支持的版本配套和 CI 部署不在本次变更范围内，仍需使用真实编译器/设备进行验证。

当自动发现过程中未找到 BiSheng 时，CMake 会跳过可选的 kernel 编译，而无需 NPU 架构或 Ascend C 头文件。
显式配置的无效 `BISHENG` 仍视为错误。
没有 BiSheng 时，主机启动接口在调用 `barrier()`、`put_signal()` 或 `wait_signal()` 时报告对称内存 kernel 未启用。
有 BiSheng 时，这些接口直接调用嵌入的 kernel。
没有单独的对称内存共享库或运行时符号查找。
启动接口和工作区大小查询定义在 `.asc` 文件中；当 kernel 未启用时，主机实现提供报错版本。
两者都使用 `NPUSHMEMSymmetricMemoryKernels.hpp` 进行声明。
设备原语、信号状态和超时辅助函数是 `.asc` 实现的私有内容；它们不会将 Ascend C 依赖引入主机头文件。
