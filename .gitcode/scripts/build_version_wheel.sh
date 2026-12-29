#!/usr/bin/env bash
set -eo pipefail

python="python${PY_VERSION}"
arch="$(uname -m)"
abi="cp${PY_VERSION/./}"
torch_root="https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/torch"
build_version="${BUILD_TARGET#v}"
torch_version="${TORCH_WHEEL_VERSION:?Missing planned torch wheel version}"
torch_directory="v${build_version}"
if [[ "$torch_version" =~ ^([0-9]+\.[0-9]+\.[0-9]+)\.dev([0-9]{8})$ && "${BASH_REMATCH[1]}" == "$build_version" ]]; then
    torch_directory="master/${BASH_REMATCH[2]}"
elif [[ "$torch_version" != "$build_version" ]]; then
    echo "Invalid torch wheel version $torch_version for $BUILD_TARGET" >&2
    exit 1
fi

"$python" -m pip install "$torch_root/$torch_directory/torch-${torch_version}%2Bcpu-$abi-$abi-manylinux_2_28_$arch.whl"
git submodule update --init --recursive
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/set_env.sh
export NPU_SYMM_MEM_ARCH=dav-3510 DISABLE_INSTALL_TORCHAIR=FALSE
export BUILD_WITHOUT_SHA=1 USE_SCIKIT_BUILD_CORE=FALSE TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=32
export AUDITWHEEL_PLAT="manylinux_2_28_$arch"
export TORCH_NPU_PACKAGE_VERSION="$WHEEL_VERSION"

# Use the base torch version for code generation and the requested label for packaging.
"$python" - "$build_version" <<'PY'
import sys
from pathlib import Path

setup = Path("setup.py")
source = setup.read_text(encoding="utf-8")
# Older setup.py reads version.txt directly. Override only the packaging value
# in the disposable worktree, leaving the source version list intact.
source = source.replace("VERSION = version_f.read().strip()",
                        'VERSION = os.environ["TORCH_NPU_PACKAGE_VERSION"]')
version = repr(sys.argv[1])
for original, replacement in (
    ('python_execute, VERSION]', f'python_execute, {version}]'),
    ("'-DTORCH_VERSION=' + VERSION", f"'-DTORCH_VERSION=' + {version}"),
):
    if source.count(original) != 1:
        raise SystemExit(f"Cannot separate release version from compile target: {original}")
    source = source.replace(original, replacement, 1)
setup.write_text(source, encoding="utf-8")
PY

case "$BUILD_TARGET" in
    v2.10.0|v2.11.0|v2.12.0)
        TORCH_VERSION="$build_version" bash ci/build.sh --python="$PY_VERSION"
        ;;
    *)
        bash ci/build.sh --python="$PY_VERSION" --torch="$build_version"
        ;;
esac

# Apply the build number after auditwheel repair, regardless of the build backend.
if [[ -n "${WHEEL_BUILD_TAG:-}" ]]; then
    if ! "$python" -m wheel tags --help >/dev/null 2>&1; then
        "$python" -m pip install 'wheel==0.45.1'
    fi
    "$python" -m wheel tags --build "$WHEEL_BUILD_TAG" --remove dist/torch_npu-*.whl
fi
