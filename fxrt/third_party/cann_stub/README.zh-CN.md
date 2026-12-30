# CANN 仅链接桩

converter wheel 链接到本目录中的 C 和 C++ 桩定义。
它们使用在 `third_party` 下准备的固定版本 GE 和 CANN 头文件，并使用 converter 的 C++17 和 libstdc++ ABI=0 设置构建。
编译器生成 C++ 符号，包括所需的虚表和 RTTI。
构建该 wheel 不需要已安装的 CANN 库或 GE 源码树。

每个桩函数在被调用时会陷入（trap）。
在少数文件中补全的私有实现类型仅用于编译构造/析构桩；其布局并非运行时实现。
这些 DSO 绝不能安装或用于运行模型。
CMake 不会安装它们。
`check_link.py` 检查 converter 的导入，并拒绝产物中的桩标记或桩运行时搜索路径。

该 wheel 保留 CANN SONAME 依赖；运行它需要兼容的真实 CANN 库。
converter 不直接链接 protobuf；GE 仍可能在内部使用它。
仅凭 C++ 符号名无法保证固定头文件、编译器设置和运行时库之间的 C++ ABI 兼容性。

添加导入 API 时，请将其匹配的声明和陷入定义添加到提供该 API 的库的源文件中。
使用与 converter 相同的固定头文件进行编译。
对于新库，请将其 target 和 SONAME 添加到 `CMakeLists.txt` 中。
重新构建并检查 `check_link.py` 的缺失符号诊断信息；同时针对预期的真实 CANN 运行时进行核对，因为仅链接检查无法证明运行时 ABI 或提供方的兼容性。
