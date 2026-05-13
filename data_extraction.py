"""
数据提取模块
- 用 folder 查向量库，先检索相关文档再调 LLM 提取数据
- 支持 10 万+ 篇文献
- [优化] 游标流式读取文档，不再一次性加载全部全文到内存
- [优化] 提取结果在后端直接落库，不通过 HTTP 响应全量返回前端
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import re
import json
import time
import concurrent.futures
from openai import OpenAI

import config

MAX_WORKERS = 8


def extract_json_blocks(response_list):
    result = []
    pattern = re.compile(r'```json\s*(.*?)\s*```', re.DOTALL)
    for item in response_list:
        json_blocks = pattern.findall(item)
        for block in json_blocks:
            try:
                cleaned_block = block.strip()
                if not cleaned_block:
                    continue
                json_data = json.loads(cleaned_block)
                if isinstance(json_data, list):
                    for entry in json_data:
                        if isinstance(entry, dict):
                            for k, v in entry.items():
                                entry[k] = str(v) if v is not None else 'N/A'
                            result.append(entry)
                elif isinstance(json_data, dict):
                    for k, v in json_data.items():
                        json_data[k] = str(v) if v is not None else 'N/A'
                    result.append(json_data)
            except json.JSONDecodeError as e:
                print(f"JSON解析错误：{str(e)}")
    return result


def _clean_parsed_data(parsed_data):
    """清洗提取到的数据"""
    valid_data = []
    for item in parsed_data:
        if isinstance(item, dict) and item:
            cleaned = {}
            for k, v in item.items():
                s = str(v) if v is not None else 'N/A'
                cleaned[k] = 'N/A' if s in ('nan', 'NaN', 'None', 'null', '') else s
            valid_data.append(cleaned)
    return valid_data


def extract_data(folder, custom_prompt=None):
    """
    从向量库取出所有文档，调 LLM 按提示词提取数据。
    优化：游标逐行读取 + 后端直接落库。

    Returns:
        dict: {'record_id': str, 'row_count': int} 或 None
    """
    from vector_store_manager import get_vector_store_manager
    manager = get_vector_store_manager()

    if not manager.folder_has_vector_store(folder):
        print(f"✗ 文件夹 '{folder}' 的向量库不存在")
        return None

    info = manager.get_folder_info(folder)
    if not info or info['file_count'] == 0:
        print("文件夹中没有文档")
        return None

    print(f"\n📂 文件夹 '{folder}' 共 {info['file_count']} 篇文档，开始逐篇提取...")

    if not custom_prompt:
        raise ValueError("未选择提示词，请在数据提取界面选择一个提示词后再开始")

    CHUNK_LIMIT  = 12000
    SUBMIT_BATCH = 500   # 每批最多同时持有 500 个任务，控制内存

    import sqlite3
    db_path = manager._db_path(folder)

    _client = OpenAI(api_key=config.EXTRACT_API_KEY, base_url=config.EXTRACT_BASE_URL)
    _model  = config.EXTRACT_MODEL

    def call_llm(task):
        idx, label, chunk = task
        user_content = custom_prompt + f"\n\nHere is the paper:\n{chunk}"
        for attempt in range(3):
            try:
                res = _client.chat.completions.create(
                    model=_model,
                    messages=[{"role": "user", "content": user_content}],
                    temperature=0.5,
                    stream=False,
                    timeout=120
                )
                print(f"  ✓ [{idx}] {label}")
                return res.choices[0].message.content
            except Exception as e:
                print(f"  ✗ [{idx}] {label} 第{attempt+1}次失败: {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)
        return ""

    def _iter_tasks():
        """游标逐行读取文档，逐条 yield 任务，全程不将所有数据驻留内存"""
        conn = sqlite3.connect(db_path, timeout=30)
        conn.execute('PRAGMA journal_mode=WAL')
        cursor = conn.execute('SELECT doc_id, title, full_text FROM documents ORDER BY doc_id')
        doc_count = 0
        try:
            while True:
                row = cursor.fetchone()
                if row is None:
                    break
                _, title, full_text = row
                if not full_text:
                    continue
                doc_count += 1
                if len(full_text) <= CHUNK_LIMIT:
                    yield (doc_count, title, full_text)
                else:
                    parts = [full_text[j:j + CHUNK_LIMIT]
                             for j in range(0, len(full_text), CHUNK_LIMIT)]
                    for k, part in enumerate(parts):
                        yield (doc_count, f"{title} [块{k+1}/{len(parts)}]", part)
        finally:
            conn.close()

    # 预先知道文件数，供进度日志使用
    total_docs = info['file_count']
    print(f"✅ 开始逐批提取，共 {total_docs} 篇文档，每批 {SUBMIT_BATCH} 个任务，并发数 {MAX_WORKERS}")

    from extraction_store import save_record
    t0          = time.time()
    all_valid   = []
    batch       = []
    task_total  = 0
    task_ok     = 0
    record      = None

    task_gen = _iter_tasks()

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        def _flush_batch(b):
            nonlocal task_ok
            futures = {executor.submit(call_llm, t): t for t in b}
            responses = []
            for future in concurrent.futures.as_completed(futures):
                r = future.result()
                if r:
                    responses.append(r)
                    task_ok += 1
            return responses

        for task in task_gen:
            batch.append(task)
            task_total += 1
            if len(batch) >= SUBMIT_BATCH:
                responses = _flush_batch(batch)
                batch = []
                parsed = _clean_parsed_data(extract_json_blocks(responses))
                all_valid.extend(parsed)
                print(f"  ✓ 已完成 {task_ok}/{task_total} 个任务，累计 {len(all_valid)} 条数据")

        # 处理最后一批
        if batch:
            responses = _flush_batch(batch)
            parsed = _clean_parsed_data(extract_json_blocks(responses))
            all_valid.extend(parsed)

    print(f"✅ 提取完成，耗时 {time.time()-t0:.1f}s，成功 {task_ok}/{task_total} 个任务")

    if not all_valid:
        return None

    record = save_record(
        name=f"{folder} 自动提取",
        folder=folder,
        prompt_name=custom_prompt[:50] if custom_prompt else '',
        data=all_valid
    )

    print(f"✅ 提取结果已自动保存，record_id={record['id']}，共 {record['row_count']} 行")

    return {
        'record_id': record['id'],
        'row_count': record['row_count'],
        'name':      record['name']
    }
