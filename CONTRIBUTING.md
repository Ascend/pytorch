# TorchNPU Contribution Guide

Thank you for considering contributing to TorchNPU! We welcome all forms of contributions, including bug fixes, feature enhancements, and documentation improvements. Whether you are an experienced developer or participating in an open source project for the first time, your help is greatly appreciated.

## Project Introduction

TorchNPU is a deep learning adaptation plugin based on Ascend NPU, deeply optimized and adapted for Huawei Ascend NPU. This project provides API compatibility with upstream PyTorch and fully leverages the computing power of Ascend chips.

### Project Architecture

```text
pytorch
├── docs/                           # Project documentation
├── ci/                             # CI build scripts
├── tools/                          # Development tools
├── cmake/                          # CMake configuration
├── torch_npu/                      # NPU core adaptation module
│   ├── csrc/                       # C++ backend implementation
│   ├── distributed/                # Distributed Python interfaces
│   ├── _inductor/                  # Inductor backend adaptation
│   ├── dynamo/                     # Dynamo compiler adaptation
│   ├── npu/                        # NPU Python interfaces
│   ├── profiler/                   # Profiling Python interfaces
│   ├── _afd/                       # AFD Python interfaces
│   ├── _logging/                   # Logging module Python interfaces
│   ├── asd/                        # Asynchronous detection tool
│   ├── contrib/                    # Contributed extension modules
│   ├── onnx/                       # ONNX adaptation
│   └── optim/                      # Optimizer adaptation
├── third_party/                    # Third-party dependencies
├── torchnpugen/                    # Code generation tool
├── examples/                       # Sample code
└── test/                           # Test cases
```

### Core Module Descriptions

| Module | Description |
|----------------------------|--------------------------------------------------------------------------|
| `torch_npu/csrc/core/npu` | NPU core components: event management (NPUEvent), stream management (NPUStream), graph execution (NPUGraph), device guard (NPUGuard), and memory management |
| `torch_npu/csrc/aten` | ATen operator NPU backend: operator registration, dispatch, and implementation adaptation |
| `torch_npu/csrc/framework` | Operator command framework: OpCommand, kernel dispatch, and operator builder |
| `torch_npu/npu/aclnn` | ACLNN operator Python interface: wrapper for the AscendCL NPU operator library |
| `torch_npu/npu/amp` | Automatic mixed precision: GradScaler and FP16/BF16 support |
| `torchnpugen` | Code generation tool: automatic differentiation code generation and code templates |
| `examples` | Sample code: distributed communication, model inference, and ResNet samples |
| `third_party/op-plugin` | Operator plugin: custom operator implementation and TorchNPU operator overrides |
| `test/npu` | NPU functional tests: device management, memory allocation, and operator tests |

## Contribution Overview

### Ways to Contribute

We look forward to your participation! Every contribution is an important force driving TorchNPU forward:

- **Report issues**: Report bugs or submit feature suggestions to help us find and resolve problems.
- **Propose solutions**: Propose technical solutions or architecture designs to guide the project's evolution.
- **Contribute code**: Submit code fixes or new feature implementations and participate directly in project development.
- **Improve documentation**: Improve the documentation or add missing content to make the project easier to read.
- **Review code**: Review pull requests to help improve code quality.
- **Help the community**: Answer questions and share solutions to help more developers.
- **Share and promote**: Share the project on blogs and social media to expand community influence.

### Communication Channels

We provide multiple communication channels so that you can participate in community interaction:

- **[Issues](https://gitcode.com/Ascend/pytorch/issues)**: Use them to report bugs and propose feature suggestions.
- **[Pull Requests](https://gitcode.com/Ascend/pytorch/pulls)**: Use them for code review and discussion.
- **[SIG](https://gitcode.com/Ascend/community/tree/master/AscendForPyTorch/sigs)**: Community collaboration organizations divided by technical domain, responsible for code review and technical decisions.

### Contribution Scenarios

Submitting an issue is the first step in contributing. When [creating an issue](https://gitcode.com/Ascend/pytorch/issues/create/choose), select the corresponding template:

#### Bug Report

When you find a bug, submit an issue using the 🐛 Bug report template. The template contains the following required fields:

- **Environment information**: operating system, Ascend hardware information, CANN software version, and the corresponding installed software versions.
- **🐛 Problem description**: describe the specific symptoms and reproduction scenarios of the bug clearly and concisely. If the bug is reproducible, provide a **minimal reproducible sample** (removing unrelated code and business dependencies so that it can run directly), and paste the error message that contains the **full traceback**.

> ⚠️ Remember to remove sensitive information: before submitting, remove API keys, passwords, private addresses, personal data, and other sensitive information. Use placeholders such as `<TOKEN>` when necessary.

#### Feature Request

When you have suggestions for new features or ideas for performance optimization, submit them using the ✨ Feature request template. The template contains the following fields:

- **💻 Requirement background, current status, the feature content you want to implement, the specific design plan, and the test plan** (required): describe the requirement scenario, the reason why it currently cannot be met, and the proposed feature content and design approach. You can attach related issue or PR links.
- **Alternatives**: describe other implementation approaches you have considered.
- **Additional notes**: other relevant notes or screenshots.

#### RFC (Proposal)

For significant architecture changes or technical plans, start an RFC using the 📜 RFC (Request for Comments) template and proceed with implementation after community discussion and review. The RFC template is a structured document whose main sections include:

- **Overview**: introduction, motivation, goals, and non-goals.
- **Use case analysis**: scenario use cases, key performance indicators, and security, privacy, and DFX requirements.
- **Design**: overall design, technology selection, function and performance design, security, privacy, and DFX design, and programming and invocation design (including interface definitions).
- **Test design**: unit tests, integration tests, and end-to-end tests.
- **Disadvantages and risks**: breaking changes, performance regressions, implementation cost, compatibility, and so on.
- **Existing technologies**: reference similar designs in other projects or communities.
- **Open questions**: open issues awaiting community discussion and decision.

## Contribution Workflow

To ensure that your contribution proceeds smoothly, follow the workflow below:

### Step 1: Sign the CLA

Before you submit code to the TorchNPU community for the first time, sign the CLA (Contributor License Agreement).

- **Individual contributors**: refer to the [ICLA online documentation](https://clasign.osinfra.cn/sign-cla/690ca9ddf91c03dee6082ab1/individual).
- **Enterprise contributors**: refer to the [CCLA online documentation](https://clasign.osinfra.cn/sign-cla/690ca9ddf91c03dee6082ab1/employee).

### Step 2: Submit an Issue

Before you start development, submit an issue describing the problem you want to solve or the feature you suggest, so that the community can understand and discuss it. For the detailed format requirements of issues, refer to [Contribution Scenarios](#contribution-scenarios).

### Step 3: Community Discussion

After submitting the issue, discuss it in the community and confirm that the approach is feasible before you start development.

#### Claim a Task

To fix a bug, comment `/assign` under the corresponding issue to claim the task and avoid duplicate development by multiple people.

#### SIG Review

The following types of changes require community review through the SIG (Special Interest Group) mechanism:

- **Patch replacement**: replacing patches of TorchNPU native interfaces.
- **Header macro updates**: adding or modifying macro definitions.
- **API interface changes**: adding, modifying, or deleting public APIs.
- **Core component changes**: modifications to core modules such as memory management and device management.
- **RFC proposals**: for significant architecture changes or technical plans, start an RFC first to collect community feedback.

SIGs are community collaboration organizations divided by technical domain, responsible for code review and technical decisions. For the detailed SIG list, refer to the [Ascend community SIG page](https://gitcode.com/Ascend/community/tree/master/AscendForPyTorch/sigs). For changes of the types above, apply for community review through the SIG mechanism in the PR.

### Step 4: Fork and Clone

1. **Fork the repository**: On the GitCode platform, click the "Fork" button in the upper-right corner of the repository to create a copy under your personal account.

2. **Clone it locally**:

   ```bash
   git clone https://gitcode.com/<your-username>/pytorch.git
   cd pytorch
   ```

3. **Create a development branch**:

   ```bash
   git checkout -b {new_branch_name} origin/master
   ```

### Step 5: Code Development

Follow the coding styles below to keep TorchNPU easy to develop, review, and maintain.

#### Coding Guidelines

- **Python**: It is recommended to use the [PEP 8 style guide](https://pep8.org/).
- **C++**: It is recommended to use the [Google C++ Style Guide](http://google.github.io/styleguide/cppguide.html).

#### Refactoring Guidelines

We encourage developers to refactor code to eliminate code smells. All code should conform to the coding style and test style requirements.

#### Environment Setup

For detailed installation instructions (including dependencies of each version and environment requirements), refer to the [Ascend community installation guide](https://www.hiascend.com/document/detail/zh/Pytorch/master/installguide/ref/docs/zh/installation_guide/references/building_from_source.md).

Quick build commands:

```bash
# Install dependencies and compile
bash ci/build.sh --python=3.10

# Build for a specific PyTorch version (2.13 and later are supported; the available versions are listed in version.txt)
# The value of --torch is the package version to build, and it can carry a post number (for example, 2.13.0.post1 means the post build of the 2.13 mainline)
# The corresponding major.minor PyTorch must already be installed in the environment
bash ci/build.sh --python=3.10 --torch=2.14.0

# Or compile manually with CMake
mkdir build && cd build
cmake ..
make -j$(nproc)
```

To speed up compilation, the project has built-in automatic detection logic for Ninja, the Mold linker, and CCache. For usage instructions, refer to [Compilation Acceleration](docs/en/installation_guide/references/build_acceleration.md).

### Step 6: Local Static Checks

After you finish the code development, run static checks locally to ensure that the code style and quality meet the requirements. For detailed steps, refer to [Appendix A: Local Static Checks](#appendix-a-local-static-checks).

### Building with Clang

For the method of compiling with Clang, refer to [Building with Clang](docs/en/installation_guide/references/building_with_clang.md).

### Step 7: Local Functional Verification

Write and run unit tests to ensure that the code functions correctly. If you add new features, add the corresponding test cases. For detailed steps, refer to [Appendix B: Unit Tests and Functional Verification](#appendix-b-unit-tests-and-functional-verification).

### Step 8: Submit a Pull Request

1. **Push the code to the remote repository**:

   ```bash
   git add .
   git status
   git commit -m "feat(module): *briefly describe the change*"
   git commit -s --amend  # Add a detailed description
   git push origin {new_branch_name}
   ```

   > **Note**: One PR corresponding to one commit is the recommended practice for this project. If you produce multiple incremental commits during development, use `git rebase -i` to squash them into a single commit before pushing to keep the commit history clean.

2. **Create a pull request**

Create a pull request on GitCode and complete it based on the [PR template](./.gitcode/PULL_REQUEST_TEMPLATE.md):

- Merge source
- Modification plan
- Documentation changes
- Interface changes
- Functional verification
- Checklist

After confirming that the information is complete and accurate, submit the pull request and wait for code review.

### Step 9: Trigger Gate Checks

After submitting the PR, type `compile` in the PR comment area to trigger the gate checks. For more information about bot commands, refer to the [Ascend community Bot usage guide](https://gitcode.com/Ascend/infrastructure/blob/master/docs/robot/robot%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md).

Gate failures mainly include the following types. Resolve them based on the relevant prompts:

- **Compilation failure**: find the cause of the compilation failure, resolve it, and recompile.
- **Static check failure**: follow the prompts to find and fix the problems in the code (such as code style and potential bugs).
- **UT test failure**: follow the prompts to find the failing test cases and check the cause.

### Step 10: Code Review and Merge

#### PR Merge Requirements

**Merge checklist** (for detailed requirements, refer to the [PR template](./.gitcode/PULL_REQUEST_TEMPLATE.md)):

- [ ] Code compilation passes.
- [ ] Static checks pass (CppLint, CppCheck, and so on).
- [ ] UT test cases pass.
- [ ] The code style conforms to the specifications (PEP 8, Google C++ Style).
- [ ] Commit messages follow the specification (conform to Conventional Commits).
- [ ] The PR title uses the type labels correctly (feat, fix, refactor, docs, test, and so on).
- [ ] Code comments are complete and error logs are recorded correctly.
- [ ] The code implementation validates return values, null pointers, and so on.

#### Code Review Workflow

1. **Reviewer review**: after the reviewer of the corresponding module reviews the code, they type `/lgtm` in the PR comment area to indicate approval.
2. **Committer approval**: after the committer of the corresponding module approves the review, they type `/approve` in the PR comment area to indicate agreement to merge.
3. **Automatic merge**: after the PR meets the merge conditions, the bot merges the code automatically.

> **Tip**: The complete list of reviewers and committers is available by clicking the corresponding links in the first comment of the PR.

## Advanced Guide

### AI-Assisted Development

The TorchNPU project encourages the use of AI to assist development and documentation work to improve contribution efficiency. We provide the official Ascend agent-skills repository, which contains a series of AI Agent Skill configurations for the Ascend ecosystem and helps you make better use of AI coding assistants during development.

- **agent-skills repository**: [https://gitcode.com/Ascend/agent-skills](https://gitcode.com/Ascend/agent-skills)
- This repository provides Skill templates and tools commonly used in Ascend chip scenarios, which you can use for code generation, problem diagnosis, performance analysis, and other scenarios.
- The skills in the repository are being continuously updated. You are also welcome to contribute new skills or propose improvements to existing skills.

Keep the following in mind when using AI-assisted development:

- Code generated by AI still requires manual review to ensure its quality, security, and correctness.
- Follow the project's [Coding Guidelines](#step-5-code-development) and [Appendix B: Unit Tests and Functional Verification](#appendix-b-unit-tests-and-functional-verification).
- The submitted code must pass the gate checks (compilation, static checks, UT tests, and so on).

### Documentation Development Notes

#### How Documentation Is Hosted

The documentation of this project uses Markdown format and is stored in the `docs/zh/` directory of the repository, hosted on the GitCode platform together with the code.

> **Note**: The documentation is hosted in long-term stable release branches, such as `v2.7.1`. To view or modify the documentation, switch to the corresponding long-term stable release branch.

The documentation mainly contains the following categories:

- **Installation guide** (`installation_guide/`): instructions for environment preparation, source compilation, pip installation, and so on.
- **Quick start** (`quick_start/`): tutorials for getting started quickly.
- **Native API documentation** (`native_apis/`): the native API support status of each TorchNPU version.
- **Framework feature guide** (`framework_feature_guide_pytorch/`): descriptions of features such as NPU graph mode, Inductor, and memory optimization.
- **Environment variable reference** (`environment_variable_reference/`): descriptions of NPU-related environment variables.
- **Troubleshooting** (`troubleshooting/`): analysis of common issues and error codes.
- **Security statement** (`SECURITYNOTE.md`): security-related instructions.
- **Contribution guide** (`CONTRIBUTING.md`): this document.

#### How to Submit Documentation

The documentation submission workflow is the same as the code submission workflow. Refer to [Contribution Workflow](#contribution-workflow):

1. Fork the repository and create a branch locally.
2. Add or modify the corresponding Markdown files in the `docs/zh/` directory.
3. Keep the following in mind when writing documentation:
   - Use clear and accurate Chinese wording.
   - Ensure that code samples are runnable.
   - Follow the format and style of the existing documentation.
4. Submit a pull request and describe the documentation changes in the PR description.

#### CI Documentation Checks

After you submit a pull request for documentation, the CI gate automatically performs the following checks on the changed Markdown files:

- **Newline check (NEWLINE)**: ensure that the file ends with exactly one newline character and does not contain extra blank lines.
- **Trailing space check (SPACES)**: ensure that there is no extra whitespace at the end of each line.
- **Tab check (TABS)**: ensure that the file uses space indentation instead of tabs.
- **Spelling check (CODESPELL)**: use the codespell tool to check for English spelling errors.

## Community Guidelines

### Code of Conduct

We are committed to providing a friendly, safe, and inclusive environment for all participants:

- **Respect differences**: respect different viewpoints and experiences and embrace diverse cultures.
- **Open-mindedness**: accept constructive criticism and keep learning and improving.
- **Focus on contribution**: focus on what benefits the community most and drive the project forward.
- **Empathy**: show empathy toward other community members and help each other.

## Q&A

We warmly welcome every developer to participate in community discussions and look forward to growing together with you:

- **Found an unresolved problem**: you are welcome to comment in the issue and present your solution.
- **Encountered a problem that has not been handled for a long time**: perform a pre-check before solving it to avoid duplicate work.
- **Solved a problem you reported yourself**: share your solution so that the community can learn and improve together.

If you have any questions, you are always welcome to communicate and discuss them in the community. We look forward to your great contributions!

## Appendix A: Local Static Checks

The project uses [lintrunner](https://github.com/suo/lintrunner) for static checks and supports running the exact same checks locally as in CI, including Python code style (Flake8, Ruff, PYFMT), C++ formatting (ClangFormat, ClangTidy), spelling checks (Codespell), and so on.

### Install Dependencies

```bash
# Install lintrunner and uv (required by some linters)
pip install lintrunner
pip install uv
```

### Initialization (run once on first use or after an update)

```bash
# Download the external binary tools required by lintrunner (clang-format, clang-tidy, and so on)
lintrunner init
```

### Run Static Checks

```bash
# Check the file delta of the current workspace changes and the HEAD commit (workspace + HEAD)
lintrunner

# Run only the specified checks
lintrunner --take FLAKE8,RUFF,PYFMT,SPACES,TABS,NEWLINE

# Automatically fix the problems that can be fixed automatically (formatter linters; skip PYREFLY if needed)
lintrunner --skip PYREFLY -a

# Check only the file delta changed in the current workspace
git diff --name-only HEAD | xargs lintrunner
```

> **Tip**: The `--take` argument can specify running only part of the checks. The commonly used items are as follows:
>
> | Code | Description |
> |---------------|----------------------------------------------------------------|
> | `FLAKE8` | Python syntax and style checks |
> | `RUFF` | Fast Python linting and import sorting |
> | `PYFMT` | Python code formatting (usort + ruff-format) |
> | `CLANGFORMAT` | C++ code formatting |
> | `CLANGTIDY` | C++ static analysis |
> | `SPACES` | Trailing space check |
> | `TABS` | Tab character check |
> | `NEWLINE` | End-of-file newline check |
> | `CODESPELL` | Spelling check. If a word is a false positive, add it to `tools/linter/dictionary.txt` in lexicographic order and run the check again |

For more commands, refer to the [lintrunner wiki](https://github.com/pytorch/pytorch/wiki/lintrunner).

### About the Cloud Code Check in Pipelines (codecheck_pre-commit)

The `codecheck_pre-commit` task in the PR pipeline is not the local pre-commit / lintrunner. Instead, it submits the PR to a cloud code check service that runs its own rule set (including security rules). Therefore, pay attention to the following two points:

1. **Passing local checks does not mean this task passes**: The cloud rule set is not distributed with the repository, so it cannot be pre-checked locally. For example, the security rule `G.EDV.04` forbids using `shell=True` in `subprocess` (severity level: critical), and this rule is not in the `.flake8` / lintrunner configuration.
2. **How to view failure details**: The "Details" link in the PR comment requires logging in to the pipeline platform. External contributors can locate the problem as follows: after logging in to GitCode, open the pipeline run page, go to the `codecheck_pre-commit` task log, find the line starting with `openlibing_url:`, and the `entryCheckDashCode` link in that line is the check details page, where you can see the rule name, level, file, and line number.

After fixing the issues, push a new commit and comment `compile` under the PR to retrigger the pipeline (available to the PR creator; there are also `retry [task name]` and `stop`). Note: Commenting `compile` immediately after pushing may trigger the pipeline to bind to a stale commit (with the prompt "The commitId for the pipeline run does not exist" and all tasks staying in QUEUED for a long time). In this case, comment `stop`, wait about one minute, and then comment `compile` again to recover.

## Appendix B: Unit Tests and Functional Verification

### Unit Test Guidelines

- **Python**: It is recommended to use [pytest](http://pytest.org/en/latest/).
- **C++**: It is recommended to use the [Googletest Primer](https://github.com/google/googletest/blob/main/docs/primer.md).

The design intent of a test case should be reflected in its comment name.

### Functional Verification Guide

**Test case locations**:

- `test/npu/` - NPU functional tests
- `test/nn/` - network layer tests
- `test/distributed/` - distributed tests
- `test/dynamo/` - compiler tests

**Run tests** (for detailed instructions, refer to the [test documentation](./test/README.md)):

```bash
# Install test dependencies
pip3 install -r test/requirements.txt

# Synchronize the test files
cd test
bash get_synchronized_files.sh

# Run a single test file
python test_autocast.py

# Or use run_test.py
python run_test.py -i test_autocast

# Run a specified test case
python test_autocast.py -v -k test_autocast_nn_fp32

# Run the full UT
cd ..
python ci/access_control_test.py --all
```
