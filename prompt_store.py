"""
提示词管理模块
每个提示词单独存一个 JSON 文件，放在 prompts/ 文件夹中。
文件名格式：{uuid}.json
"""

import os
import json
import uuid
from datetime import datetime

def _get_data_dir():
    import sys
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        if os.path.basename(exe_dir).lower() == 'bin':
            return os.path.dirname(exe_dir)
        return exe_dir
    return os.path.dirname(os.path.abspath(__file__))

PROMPT_DIR = os.path.join(_get_data_dir(), 'prompts')


def _ensure_dir():
    os.makedirs(PROMPT_DIR, exist_ok=True)


def _file_path(prompt_id):
    return os.path.join(PROMPT_DIR, f'{prompt_id}.json')


def _read_file(prompt_id):
    path = _file_path(prompt_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _write_file(prompt):
    _ensure_dir()
    with open(_file_path(prompt['id']), 'w', encoding='utf-8') as f:
        json.dump(prompt, f, ensure_ascii=False, indent=2)


def list_prompts():
    """返回所有提示词列表（不含完整内容）"""
    _ensure_dir()
    result = []
    for fname in os.listdir(PROMPT_DIR):
        if not fname.endswith('.json'):
            continue
        p = _read_file(fname[:-5])
        if p:
            result.append({
                'id': p['id'],
                'name': p['name'],
                'description': p.get('description', ''),
                'created_at': p.get('created_at', '')
            })
    result.sort(key=lambda x: x.get('created_at', ''), reverse=True)
    return result


def get_prompt(prompt_id):
    """按 id 获取完整提示词"""
    return _read_file(prompt_id)


def create_prompt(name, content, description=''):
    """新建提示词，返回新建的对象"""
    _ensure_dir()
    new_p = {
        'id': str(uuid.uuid4()),
        'name': name.strip(),
        'description': description.strip(),
        'content': content.strip(),
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M')
    }
    _write_file(new_p)
    return new_p


def update_prompt(prompt_id, name=None, content=None, description=None):
    """更新提示词，返回更新后对象或 None"""
    p = _read_file(prompt_id)
    if p is None:
        return None
    if name is not None:
        p['name'] = name.strip()
    if content is not None:
        p['content'] = content.strip()
    if description is not None:
        p['description'] = description.strip()
    _write_file(p)
    return p


def delete_prompt(prompt_id):
    """删除提示词，返回是否成功"""
    path = _file_path(prompt_id)
    if not os.path.exists(path):
        return False
    os.remove(path)
    return True
