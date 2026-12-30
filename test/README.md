# Introduction

The test directory contains test cases related to PTA.

## Install Dependencies

`pip3 install -r requirements.txt`

## Complete the Scripts

This operation requires network access.

```shell
cd test
bash get_synchronized_files.sh
```

The operations above automatically complete the files or folders listed in testfiles_synchronized.txt and testfolder_synchronized.txt.

## Skip Failing Test Cases

`export DISABLED_TESTS_FILE=./unsupported_test_cases/.pytorch-disabled-tests.json`

If the test cases are not run from the test directory, pass the absolute path of .pytorch-disabled-tests.json.

## Execution Methods

### Run a Single Test Script

Run files whose names start with test. Take test_autocast.py as an example:

Method 1:

`python test_autocast.py`

Method 2:

`python run_test.py -i test_autocast`

Note: Some scripts whose names start with test are not run directly. For example, the test scripts under jit run through test_jit.py.

### Run Specific Test Cases

Pass the specific test case name through the -k parameter. Take test_autocast.py as an example:

Method 1:

`python test_autocast.py -v -k test_autocast_nn_fp32`

Method 2:

`python run_test.py -v -i test_autocast -- -k test_autocast_nn_fp32`

### Run the Full UT Suite

```shell
# go to the parent directory of the test directory
cd ../
```

Run the full non-distributed test cases:

```shell
python ci/access_control_test.py --all
```

Run the full distributed test cases:

```shell
python ci/access_control_test.py --distributed
```

## FAQ

1. Error: "dictionary changed size during iteration".

    If the Python environment is version 3.8.1 and the error occurs in unitest/case.py, the cause may be that sys.modules has been modified. Third-party packages may modify sys.modules, for example, beartype.
    This is a known bug in Python 3.8.1/3.9.0. Apply the fix described at https://github.com/python/cpython/issues/73806: change
    `for v in sys.modules.values()` 
    to
    `for v in list(sys.modules.values())`

    Test case that reproduces the problem:
    `python test_jit.py -v -k test_annotated_empty_dict`

2. Purpose of the test_public_bindings.py test case

    This test case verifies the public API specification. If it reports an error, confirm whether the reported API should be public, and modify it according to the error message.
