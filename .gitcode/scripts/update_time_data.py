# -*- coding: UTF-8 -*-

import os
import sys
import json
import argparse
from datetime import datetime


def get_timestamp():
    """获取当前时间戳，格式为年月日时分秒微秒"""
    return int(datetime.now().strftime("%Y%m%d%H%M%S%f"))


def round_one_decimal(value):
    """保留一位小数"""
    return round(value, 1)


def merge_timedata(first_timedata, second_timedata):
    """
    将本次的耗时数据合并到OBS的耗时数据文件中。

    合并规则：
    遍历本次耗时数据文件中的用例文件名，对于每一个用例文件的数据：
    (1) 如果OBS文件中不存在这个用例文件名，直接增加本次文件中这个用例文件的数据
    (2) 如果OBS文件中存在这个用例文件：
        a) 如果OBS文件中总耗时 < 300，用OBS文件耗时 * 0.9 + 本次文件耗时 * 0.1 更新
        b) 如果OBS文件中总耗时 >= 300 但没有类级别耗时数据，用本次文件数据覆盖
        c) 如果OBS文件中总耗时 >= 300 且有类级别耗时数据：
           - 先更新类级别耗时数据（相同类用加权平均，新类直接添加）
           - 再重新计算所有类的时间之和作为更新后的总耗时
    """
    for test_name, second_data in second_timedata.items():
        if test_name not in first_timedata:
            # 规则(1): OBS文件中不存在该用例文件，直接添加
            first_timedata[test_name] = second_data
            continue

        first_data = first_timedata[test_name]
        first_total = first_data.get('total_time', 0)
        second_total = second_data.get('total_time', 0)

        if first_total < 300:
            # 规则(2a): 总耗时 < 300，加权平均
            new_total = round_one_decimal(first_total * 0.9 + second_total * 0.1)
            first_data['total_time'] = new_total
        elif not first_data.get('classes'):
            # 规则(2b): 总耗时 >= 300 但没有类级别数据，用本次文件数据覆盖
            first_timedata[test_name] = second_data
        else:
            # 规则(2c): 总耗时 >= 300 且有类级别数据，逐类更新
            first_classes = first_data['classes']
            second_classes = second_data.get('classes', {})

            for class_name, second_class_time in second_classes.items():
                if class_name in first_classes:
                    first_class_time = first_classes[class_name]
                    new_class_time = round_one_decimal(first_class_time * 0.9 + second_class_time * 0.1)
                    first_classes[class_name] = new_class_time
                else:
                    first_classes[class_name] = second_class_time

            # 重新计算总耗时为所有类时间之和
            new_total = round_one_decimal(sum(first_classes.values()))
            first_data['total_time'] = new_total

    return first_timedata


def load_json_file(file_path):
    """从文件加载JSON内容，文件为空或无效时返回None"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if not content:
                return None
            return json.loads(content)
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description='将本次的耗时数据合并到OBS文件中')
    parser.add_argument('first_file', help='OBS文件路径（包含元数据和耗时数据）')
    parser.add_argument('second_file', help='本次耗时数据文件路径（仅包含耗时数据）')
    args = parser.parse_args()

    first_file_path = args.first_file
    second_file_path = args.second_file

    # 规则1: 如果本次文件不存在，不做任何操作，直接退出
    if not os.path.exists(second_file_path):
        print(f"本次耗时数据文件不存在: {second_file_path}，无需操作。")
        return 1

    # 加载本次文件内容（耗时数据）
    second_timedata = load_json_file(second_file_path)
    if second_timedata is None or not isinstance(second_timedata, dict) or not second_timedata:
        print(f"本次耗时数据文件为空或无效: {second_file_path}，无需操作。")
        return 1

    # 检查OBS文件是否存在且有有效内容
    first_content = None
    if os.path.exists(first_file_path):
        first_content = load_json_file(first_file_path)
        if first_content is None or not isinstance(first_content, dict):
            print(f"基线耗时数据文件为空或无效: {first_file_path}")
            return 1

    # 规则2: OBS文件不存在或为空json，用本次文件内容覆盖并补上元数据
    if first_content is None or first_content == {} or not isinstance(first_content, dict):
        timestamp = get_timestamp()
        first_content = {
            'timestamp': timestamp,
            'timedata': second_timedata
        }
    else:
        # 规则3: 两个文件都存在，合并耗时数据
        first_timedata = first_content.get('timedata', {})
        if not isinstance(first_timedata, dict):
            first_timedata = {}
        merge_timedata(first_timedata, second_timedata)
        first_content['timedata'] = first_timedata
        first_content['timestamp'] = get_timestamp()

    # 写入合并后的结果
    try:
        with open(first_file_path, 'w', encoding='utf-8') as f:
            json.dump(first_content, f, indent=2, ensure_ascii=False)
    except OSError as e:
        print(f"写入耗时数据失败: {first_file_path}: {e}")
        return 1

    print(f"耗时数据合并成功，已写入: {first_file_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
