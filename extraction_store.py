"""
数据提取结果存储模块
每条提取记录存为独立 JSON 文件，放在 extraction_results/ 文件夹中。
文件名格式：{uuid}.json

[优化] 新增 _index.json 索引文件：
- list_records() 只读索引，不再逐个打开 JSON 文件
- save_record / delete_record 时同步更新索引
"""

import os
import json
import uuid
import threading
from datetime import datetime

def _get_data_dir():
    import sys
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        if os.path.basename(exe_dir).lower() == 'bin':
            return os.path.dirname(exe_dir)
        return exe_dir
    return os.path.dirname(os.path.abspath(__file__))

STORE_DIR = os.path.join(_get_data_dir(), 'extraction_results')
_INDEX_FILE = os.path.join(STORE_DIR, '_index.json')
_index_lock = threading.Lock()


def _ensure_dir():
    os.makedirs(STORE_DIR, exist_ok=True)


def _file_path(record_id):
    return os.path.join(STORE_DIR, f'{record_id}.json')


def _read_file(record_id):
    path = _file_path(record_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _write_file(record):
    _ensure_dir()
    with open(_file_path(record['id']), 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def _load_index():
    if not os.path.exists(_INDEX_FILE):
        return {}
    try:
        with open(_INDEX_FILE, 'r', encoding='utf-8') as f:
            entries = json.load(f)
        return {e['id']: e for e in entries}
    except Exception:
        return {}


def _save_index(index_map):
    _ensure_dir()
    entries = sorted(index_map.values(), key=lambda x: x.get('created_at', ''), reverse=True)
    with open(_INDEX_FILE, 'w', encoding='utf-8') as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def _rebuild_index():
    """全量重建索引（首次升级或索引损坏时调用）"""
    _ensure_dir()
    index_map = {}
    for fname in os.listdir(STORE_DIR):
        if not fname.endswith('.json') or fname == '_index.json':
            continue
        r = _read_file(fname[:-5])
        if r:
            index_map[r['id']] = {
                'id': r['id'],
                'name': r['name'],
                'folder': r.get('folder', ''),
                'prompt_name': r.get('prompt_name', ''),
                'row_count': r.get('row_count', 0),
                'col_count': r.get('col_count', 0),
                'columns': r.get('columns', []),
                'created_at': r.get('created_at', '')
            }
    _save_index(index_map)
    return index_map


def list_records():
    """返回所有记录的摘要列表（只读索引文件，O(1) 文件操作）"""
    with _index_lock:
        index_map = _load_index()
        if not index_map:
            existing = [f for f in os.listdir(STORE_DIR) if f.endswith('.json') and f != '_index.json'] if os.path.exists(STORE_DIR) else []
            if existing:
                index_map = _rebuild_index()
        return sorted(index_map.values(), key=lambda x: x.get('created_at', ''), reverse=True)


def get_record(record_id):
    """按 id 获取完整记录（含数据）"""
    return _read_file(record_id)


def save_record(name, folder, prompt_name, data):
    """保存提取结果并更新索引"""
    _ensure_dir()
    columns = list(data[0].keys()) if data else []
    record = {
        'id': str(uuid.uuid4()),
        'name': name.strip(),
        'folder': folder,
        'prompt_name': prompt_name,
        'row_count': len(data),
        'col_count': len(columns),
        'columns': columns,
        'data': data,
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M')
    }
    _write_file(record)

    summary = {k: v for k, v in record.items() if k != 'data'}
    with _index_lock:
        index_map = _load_index()
        index_map[record['id']] = summary
        _save_index(index_map)

    return record


def delete_record(record_id):
    """删除记录并更新索引"""
    path = _file_path(record_id)
    if not os.path.exists(path):
        return False
    os.remove(path)

    with _index_lock:
        index_map = _load_index()
        index_map.pop(record_id, None)
        _save_index(index_map)

    return True
