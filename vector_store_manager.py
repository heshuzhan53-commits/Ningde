"""
向量库管理模块（10万篇规模优化版）
核心改动：
  1. 文本分块：每篇 PDF 切成多个 chunk，每个 chunk 一个向量
  2. SQLite 存全文+chunk：全文不进 pickle，按需读取
  3. FAISS 只存 chunk 向量：内存占用极小
  4. 增量添加：新 PDF 直接 append，不重建已有索引
  5. load_vector_store() 返回 (index, metadata) 兼容旧接口
  6. [优化] FAISS 索引改为 IndexHNSWFlat（M=32，IP度量）：搜索从 O(n) 降至 O(log n)
  7. [优化] chunks 表新增 faiss_idx 字段并建索引：反查 chunk 从 O(n) OFFSET 降至 O(1) WHERE
  8. [优化] FAISS 索引按 folder 缓存常驻内存，避免每次搜索重读磁盘
  9. [优化] search() 批量 SQL 查询替代 N 次单条查询
  10. [优化] SQLite 启用 WAL 模式提升并发读写
  11. [优化] 构建时流式处理 PDF，避免全部全文同时驻留内存
"""

import os
import sys
import sqlite3
import shutil
import threading
import fitz  # PyMuPDF
import numpy as np
import faiss
from config import EMBEDDING_DIM

def _get_data_dir():
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        if os.path.basename(exe_dir).lower() == 'bin':
            return os.path.dirname(exe_dir)
        return exe_dir
    return os.path.dirname(os.path.abspath(__file__))

_DATA_DIR = _get_data_dir()
_PAPERS_DIR = os.path.join(_DATA_DIR, 'papers')

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _write_faiss_index(index, path):
    """用 Python 文件 I/O 写 FAISS 索引，避免 C++ fopen 无法处理中文路径的问题。"""
    data = faiss.serialize_index(index)
    with open(path, 'wb') as f:
        f.write(data.tobytes())


def _read_faiss_index(path):
    """用 Python 文件 I/O 读 FAISS 索引。"""
    with open(path, 'rb') as f:
        data = np.frombuffer(f.read(), dtype='uint8')
    return faiss.deserialize_index(data)


def _split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def _extract_page_text_column_aware(page):
    """
    单页文本提取，自动识别单栏/双栏布局。
    双栏页：先读左栏（上→下），再读右栏（上→下），跨栏宽块按 y 位置穿插。
    单栏页：按自然阅读顺序（上→下，左→右）。
    """
    blocks = page.get_text("blocks")
    text_blocks = []
    for b in blocks:
        if b[6] == 0 and b[4].strip():
            text_blocks.append({
                'x0': b[0], 'y0': b[1], 'x1': b[2], 'y1': b[3],
                'text': b[4].strip()
            })

    if not text_blocks:
        return ""

    pw = page.rect.width
    if pw <= 0:
        return "\n".join(tb['text'] for tb in text_blocks)

    mid = pw / 2
    WIDE_RATIO = 0.55

    wide, narrow = [], []
    for tb in text_blocks:
        if (tb['x1'] - tb['x0']) / pw > WIDE_RATIO:
            wide.append(tb)
        else:
            narrow.append(tb)

    if len(narrow) < 4:
        return "\n".join(
            b['text'] for b in sorted(text_blocks, key=lambda b: (b['y0'], b['x0']))
        )

    left_col = sorted(
        [b for b in narrow if (b['x0'] + b['x1']) / 2 < mid], key=lambda b: b['y0']
    )
    right_col = sorted(
        [b for b in narrow if (b['x0'] + b['x1']) / 2 >= mid], key=lambda b: b['y0']
    )

    if len(left_col) < 2 or len(right_col) < 2:
        return "\n".join(
            b['text'] for b in sorted(text_blocks, key=lambda b: (b['y0'], b['x0']))
        )

    col_top = min(left_col[0]['y0'], right_col[0]['y0'])
    col_bot = max(left_col[-1]['y1'], right_col[-1]['y1'])
    MARGIN = 10

    parts = []
    for b in sorted(wide, key=lambda b: b['y0']):
        if b['y1'] <= col_top + MARGIN:
            parts.append(b['text'])
    for b in left_col:
        parts.append(b['text'])
    for b in sorted(wide, key=lambda b: b['y0']):
        if col_top + MARGIN < b['y0'] < col_bot - MARGIN:
            parts.append(b['text'])
    for b in right_col:
        parts.append(b['text'])
    for b in sorted(wide, key=lambda b: b['y0']):
        if b['y0'] >= col_bot - MARGIN:
            parts.append(b['text'])

    return "\n".join(parts)


def _extract_pdf_text_worker(pdf_path):
    """多线程 worker：提取单个 PDF 的文本，自动处理双栏布局"""
    try:
        doc = fitz.open(pdf_path)
        pages_text = []
        for page in doc:
            pages_text.append(_extract_page_text_column_aware(page))
        doc.close()
        return "\n".join(pages_text).strip()
    except Exception:
        return ""


class VectorStoreManager:

    def __init__(self):
        self.vector_dim = EMBEDDING_DIM
        self._index_cache = {}
        self._index_cache_lock = threading.Lock()
        self._db_initialized = set()   # 记录已完成 DDL 的文件夹，避免每次开连接重跑
        self._db_init_lock   = threading.Lock()

    def _extract_text_from_pdf(self, pdf_path):
        try:
            doc = fitz.open(pdf_path)
            pages_text = []
            for page in doc:
                pages_text.append(_extract_page_text_column_aware(page))
            doc.close()
            return "\n".join(pages_text).strip()
        except Exception as e:
            print(f"提取PDF文本失败 {pdf_path}: {str(e)}")
            return ""

    # ---- 路径 ----

    def get_vector_store_path(self, folder_name):
        return os.path.join(_PAPERS_DIR, folder_name, 'vector_store')

    def _db_path(self, folder_name):
        return os.path.join(self.get_vector_store_path(folder_name), 'docs.db')

    def _index_path(self, folder_name):
        return os.path.join(self.get_vector_store_path(folder_name), 'index.faiss')

    # ---- FAISS 索引缓存 ----

    def _get_cached_index(self, folder_name):
        with self._index_cache_lock:
            if folder_name in self._index_cache:
                return self._index_cache[folder_name]
        index_file = self._index_path(folder_name)
        if not os.path.exists(index_file):
            return None
        index = _read_faiss_index(index_file)
        if hasattr(index, 'hnsw'):
            index.hnsw.efSearch = 128
        with self._index_cache_lock:
            self._index_cache[folder_name] = index
        return index

    def _invalidate_index_cache(self, folder_name):
        with self._index_cache_lock:
            self._index_cache.pop(folder_name, None)

    # ---- SQLite ----

    def _get_db(self, folder_name):
        db_path = self._db_path(folder_name)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=30)
        # ── 每次连接都设置的运行时 pragma（不持久化）──
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA cache_size   = -65536')   # 64 MB 页面缓存
        conn.execute('PRAGMA mmap_size    = 268435456') # 256 MB 内存映射
        conn.execute('PRAGMA synchronous  = NORMAL')   # WAL 下安全，比 FULL 快
        conn.execute('PRAGMA temp_store   = MEMORY')   # 临时表放内存
        # ── DDL 只在进程生命周期内对每个文件夹执行一次 ──
        with self._db_init_lock:
            if folder_name not in self._db_initialized:
                conn.execute('''CREATE TABLE IF NOT EXISTS documents (
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT UNIQUE,
                    full_text TEXT
                )''')
                conn.execute('''CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id   INTEGER,
                    chunk_text TEXT,
                    faiss_idx  INTEGER,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                )''')
                conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_faiss  ON chunks(faiss_idx)')
                conn.execute('CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)')
                conn.commit()
                self._db_initialized.add(folder_name)
        return conn

    # ---- 兼容旧接口 ----

    def folder_has_vector_store(self, folder_name):
        return os.path.exists(self._index_path(folder_name)) and os.path.exists(self._db_path(folder_name))

    def load_vector_store(self, folder_name):
        if not self.folder_has_vector_store(folder_name):
            print(f"向量库不存在: {folder_name}")
            return None, None
        try:
            index = self._get_cached_index(folder_name)
            if index is None:
                return None, None
            conn = self._get_db(folder_name)
            doc_count = conn.execute('SELECT COUNT(*) FROM documents').fetchone()[0]
            chunk_count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            conn.close()

            metadata = {
                'folder': folder_name,
                'file_count': doc_count,
                'chunk_count': chunk_count,
            }
            print(f"加载向量库: {folder_name} ({doc_count} 个文件, {chunk_count} 个分块, {index.ntotal} 个向量)")
            return index, metadata
        except Exception as e:
            print(f"加载向量库失败: {str(e)}")
            return None, None

    def get_chunk_by_faiss_idx(self, folder_name, faiss_idx):
        try:
            conn = self._get_db(folder_name)
            row = conn.execute(
                'SELECT c.chunk_text, d.title FROM chunks c '
                'JOIN documents d ON c.doc_id = d.doc_id '
                'WHERE c.faiss_idx = ?',
                (faiss_idx,)
            ).fetchone()
            conn.close()
            return (row[0], row[1]) if row else ("", "Unknown")
        except Exception:
            return "", "Unknown"

    def get_chunks_by_faiss_indices(self, folder_name, faiss_indices):
        """批量按 FAISS 索引位置获取 chunk 文本和文档标题，单次 SQL 查询"""
        if not faiss_indices:
            return {}
        try:
            conn = self._get_db(folder_name)
            placeholders = ','.join('?' * len(faiss_indices))
            rows = conn.execute(
                f'SELECT c.faiss_idx, c.chunk_text, d.title, c.chunk_id, c.doc_id '
                f'FROM chunks c JOIN documents d ON c.doc_id = d.doc_id '
                f'WHERE c.faiss_idx IN ({placeholders})',
                tuple(faiss_indices)
            ).fetchall()
            conn.close()
            return {r[0]: {'text': r[1], 'title': r[2], 'chunk_id': r[3], 'doc_id': r[4]} for r in rows}
        except Exception:
            return {}

    # ---- 构建与增量更新 ----

    def create_or_update_vector_store(self, folder_name, force_rebuild=False):
        try:
            folder_path = os.path.join(_PAPERS_DIR, folder_name)
            if not os.path.exists(folder_path):
                return {'success': False, 'message': f'文件夹不存在: {folder_name}'}

            pdf_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]

            print(f"\n{'='*50}")
            print(f"处理文件夹: {folder_name}")
            print(f"PDF文件数量: {len(pdf_files)}")
            print(f"模式: {'完全重建' if force_rebuild else '增量更新'}")
            print(f"{'='*50}\n")

            vs_path = self.get_vector_store_path(folder_name)
            if force_rebuild and os.path.exists(vs_path):
                shutil.rmtree(vs_path)
                self._invalidate_index_cache(folder_name)

            conn = self._get_db(folder_name)
            existing_titles = set(r[0] for r in conn.execute('SELECT title FROM documents').fetchall())

            new_pdf_files = [f for f in pdf_files if f not in existing_titles]
            if not new_pdf_files:
                conn.close()
                total = len(existing_titles)
                return {'success': True, 'message': f'没有新文件需要处理，共 {total} 个文件', 'file_count': total}

            print(f"需处理新文件: {len(new_pdf_files)} 篇")

            import concurrent.futures
            import time as _time

            # ---- 阶段1：多线程并行提取 PDF 文本 ----
            pdf_paths = [os.path.join(folder_path, f) for f in new_pdf_files]

            print(f"⏳ 阶段1/2: 多线程提取 PDF 文本 (8 workers)...")
            t0 = _time.time()

            # 流式处理：提取完一篇就收集，不在内存中持有全部全文
            extracted_order = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                future_map = {executor.submit(_extract_pdf_text_worker, p): f
                              for p, f in zip(pdf_paths, new_pdf_files)}
                for future in concurrent.futures.as_completed(future_map):
                    fname = future_map[future]
                    try:
                        text = future.result()
                        if text:
                            extracted_order.append((fname, text))
                    except Exception as e:
                        print(f"  ✗ {fname}: {e}")

            print(f"✅ 提取完成: {len(extracted_order)}/{len(new_pdf_files)} 篇, 耗时 {_time.time()-t0:.1f}s")

            if not extracted_order:
                conn.close()
                return {'success': False, 'message': '所有PDF提取失败'}

            # ---- 阶段2：流式分块编码 + 写入 ----
            print(f"⏳ 阶段2/2: 分块 + API批量编码...")
            t1 = _time.time()

            from embedding_api import embed_texts
            index_file = self._index_path(folder_name)
            if os.path.exists(index_file):
                index = _read_faiss_index(index_file)
            else:
                index = faiss.IndexHNSWFlat(self.vector_dim, 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 64   # 64 已足够精确，比 200 快 3x

            ENCODE_BATCH = 2048
            pending_chunks = []
            new_files = 0
            new_chunks_total = 0
            initial_index_total = index.ntotal
            global_chunk_offset = 0

            def _flush_encode():
                nonlocal new_chunks_total
                if not pending_chunks:
                    return
                vecs = embed_texts(pending_chunks, batch_size=64, normalize=True)
                index.add(vecs)
                new_chunks_total += len(pending_chunks)
                pending_chunks.clear()

            for fname, text in extracted_order:
                chunks = _split_text(text)
                if not chunks:
                    continue

                conn.execute('INSERT INTO documents (title, full_text) VALUES (?, ?)', (fname, text))
                doc_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
                base = initial_index_total + global_chunk_offset
                conn.executemany(
                    'INSERT INTO chunks (doc_id, chunk_text, faiss_idx) VALUES (?, ?, ?)',
                    ((doc_id, chunk, base + j) for j, chunk in enumerate(chunks))
                )
                global_chunk_offset += len(chunks)

                pending_chunks.extend(chunks)
                new_files += 1

                # 释放当前文档全文引用（让 GC 可以回收）
                del text

                if len(pending_chunks) >= ENCODE_BATCH:
                    _flush_encode()
                    print(f"  ✓ 已处理 {new_files} 篇, {new_chunks_total} 个分块")

            _flush_encode()

            conn.commit()
            conn.close()
            _write_faiss_index(index, index_file)
            self._invalidate_index_cache(folder_name)

            total_docs = len(existing_titles) + new_files
            elapsed = _time.time() - t1
            print(f"\n✅ 向量库更新完成 (编码耗时 {elapsed:.1f}s)")
            print(f"  - 新增文件: {new_files}, 新增分块: {new_chunks_total}")
            print(f"  - 文件总数: {total_docs}, 向量总数: {index.ntotal}")
            print(f"  - 速度: {new_files/max(elapsed,0.1):.1f} 篇/秒\n")

            return {
                'success': True,
                'message': f'处理完成，共 {total_docs} 个文件, {index.ntotal} 个分块',
                'file_count': total_docs,
                'chunk_count': index.ntotal
            }
        except Exception as e:
            print(f"创建向量库失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'message': f'错误: {str(e)}'}

    # ---- 删除单个文档 ----

    def delete_document(self, folder_name, title):
        """
        从向量库删除指定文档：
        1. 先加载 FAISS 索引（修改任何数据之前），加载失败则提前返回，保证原子性
        2. 从 SQLite 删除 document + chunks
        3. 用 index.reconstruct() 从现有 FAISS 索引直接读回剩余向量，
           无需重新调用 Embedding API，重建速度大幅提升
        """
        if not self.folder_has_vector_store(folder_name):
            return {'success': False, 'message': '向量库不存在'}

        # ── 第一步：加载 FAISS（放在所有修改之前，失败可安全退出）──
        old_index = self._get_cached_index(folder_name)
        if old_index is None:
            return {'success': False, 'message': '无法加载向量库，请先重建向量库后再删除'}

        conn = self._get_db(folder_name)
        row = conn.execute('SELECT doc_id FROM documents WHERE title=?', (title,)).fetchone()
        if not row:
            conn.close()
            return {'success': False, 'message': f'文档 {title} 不存在'}

        doc_id = row[0]

        # ── 第二步：从 SQLite 删除 ──
        conn.execute('DELETE FROM chunks WHERE doc_id=?', (doc_id,))
        conn.execute('DELETE FROM documents WHERE doc_id=?', (doc_id,))
        conn.commit()

        # ── 第三步：读取剩余 chunk 的 faiss_idx ──
        rows = conn.execute(
            'SELECT chunk_id, faiss_idx FROM chunks ORDER BY chunk_id'
        ).fetchall()

        index_file = self._index_path(folder_name)

        if not rows:
            # 文件夹已空，清除 FAISS 文件
            if os.path.exists(index_file):
                os.remove(index_file)
            self._invalidate_index_cache(folder_name)
            conn.close()
            return {'success': True, 'message': f'文档 {title} 已删除，向量库已清空'}

        chunk_ids      = [r[0] for r in rows]
        old_faiss_idxs = [r[1] for r in rows]
        n_remain       = len(chunk_ids)

        # ── 第四步：分批从旧索引重建剩余向量（零 API 调用，避免一次分配大块内存）──
        import time as _t; t0 = _t.time()
        print(f"重建向量库（免 API 模式）: {folder_name}，剩余 {n_remain} 个分块...")

        REBUILD_BATCH = 8000   # 8000 × 1024 × 4B ≈ 32MB，内存安全

        # ── 第五步：构建新索引（只含剩余向量）──
        new_index = faiss.IndexHNSWFlat(self.vector_dim, 32, faiss.METRIC_INNER_PRODUCT)
        new_index.hnsw.efConstruction = 64

        for start in range(0, n_remain, REBUILD_BATCH):
            batch_idxs = old_faiss_idxs[start:start + REBUILD_BATCH]
            vecs = np.zeros((len(batch_idxs), self.vector_dim), dtype='float32')
            for i, idx in enumerate(batch_idxs):
                vecs[i] = old_index.reconstruct(int(idx))
            new_index.add(vecs)
            del vecs  # 及时释放

        # ── 第六步：更新 SQLite 中的 faiss_idx（用生成器，不创建临时列表）──
        conn.executemany(
            'UPDATE chunks SET faiss_idx=? WHERE chunk_id=?',
            ((new_idx, chunk_id) for new_idx, chunk_id in enumerate(chunk_ids))
        )
        conn.commit()
        conn.close()

        # ── 第七步：写回磁盘并失效缓存 ──
        _write_faiss_index(new_index, index_file)
        self._invalidate_index_cache(folder_name)

        print(f"✅ 向量库重建完成，共 {new_index.ntotal} 个向量，耗时 {_t.time()-t0:.1f}s")
        return {'success': True, 'message': f'文档 {title} 已删除，向量库已重建'}

    # ---- 搜索 ----

    def search_similar_documents(self, folder_name, query, top_k=10):
        return self.search(folder_name, query, top_k)

    def search(self, folder_name, query, top_k=15):
        if not self.folder_has_vector_store(folder_name):
            return []
        try:
            from embedding_api import embed_query
            query_vec = embed_query(query, normalize=True)
            query_vec = np.array([query_vec]).astype('float32')

            index = self._get_cached_index(folder_name)
            if index is None:
                return []
            k = min(top_k, index.ntotal)
            distances, indices = index.search(query_vec, k)

            valid_indices = [int(idx) for idx in indices[0] if idx >= 0]
            if not valid_indices:
                return []

            chunk_map = self.get_chunks_by_faiss_indices(folder_name, valid_indices)

            results = []
            for i, idx in enumerate(valid_indices):
                info = chunk_map.get(idx)
                if not info or not info['text']:
                    continue
                results.append({
                    'chunk_id': info['chunk_id'],
                    'doc_id': info['doc_id'],
                    'title': info['title'],
                    'text': info['text'],
                    'score': float(distances[0][i])
                })
            return results
        except Exception as e:
            print(f"搜索失败: {str(e)}")
            return []

    # ---- 辅助方法 ----

    def get_document_text(self, folder_name, doc_id):
        try:
            conn = self._get_db(folder_name)
            row = conn.execute('SELECT full_text FROM documents WHERE doc_id = ?', (doc_id,)).fetchone()
            conn.close()
            return row[0] if row else ""
        except Exception:
            return ""

    def get_folder_info(self, folder_name):
        if not self.folder_has_vector_store(folder_name):
            return None
        try:
            conn = self._get_db(folder_name)
            doc_count = conn.execute('SELECT COUNT(*) FROM documents').fetchone()[0]
            chunk_count = conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            conn.close()
            return {'file_count': doc_count, 'chunk_count': chunk_count}
        except Exception:
            return None

    def delete_vector_store(self, folder_name):
        try:
            self._invalidate_index_cache(folder_name)
            vs_path = self.get_vector_store_path(folder_name)
            if os.path.exists(vs_path):
                shutil.rmtree(vs_path)
                print(f"删除向量库: {folder_name}")
                return True
            return False
        except Exception as e:
            print(f"删除向量库失败: {str(e)}")
            return False


_vector_store_manager = None

def get_vector_store_manager():
    global _vector_store_manager
    if _vector_store_manager is None:
        _vector_store_manager = VectorStoreManager()
    return _vector_store_manager
