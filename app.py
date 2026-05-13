import os
import sys
import time
from functools import wraps
from flask import Flask, render_template, request, jsonify, send_file, Response
import io
import threading
import traceback

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ── 无外网环境兼容：关闭所有第三方库的遥测/追踪，避免无效外连导致请求挂起 ──
os.environ.setdefault('LANGCHAIN_TRACING_V2',          'false')
os.environ.setdefault('LANGCHAIN_TRACING',             'false')
os.environ.setdefault('LANGCHAIN_CALLBACKS_BACKGROUND','false')
os.environ.setdefault('LANGCHAIN_ENDPOINT',            '')
os.environ.setdefault('LANGCHAIN_API_KEY',             '')
os.environ.setdefault('ANONYMIZED_TELEMETRY',          'false')  # ChromaDB 等
os.environ.setdefault('OPENAI_LOG',                    'error')  # 关闭 openai debug 日志

def _get_bundle_dir():
    """PyInstaller 打包后资源目录（模板等静态资源）"""
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))

def _get_data_dir():
    """运行时数据目录（papers / extraction_results / prompts 存在这里）"""
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        if os.path.basename(exe_dir).lower() == 'bin':
            return os.path.dirname(exe_dir)
        return exe_dir
    return os.path.dirname(os.path.abspath(__file__))

BUNDLE_DIR = _get_bundle_dir()
DATA_DIR = _get_data_dir()

app = Flask(__name__, 
    template_folder=os.path.join(BUNDLE_DIR, 'templates'),
    static_folder=os.path.join(BUNDLE_DIR, 'static'),
    static_url_path='/static'
)
app.config['MAX_CONTENT_LENGTH'] = None
app.config['MAX_FORM_MEMORY_SIZE'] = None
app.config['MAX_FORM_PARTS'] = 200000
DEFAULT_USERNAME = 'default'

model_lock = threading.Lock()

PAPERS_DIR = os.path.join(DATA_DIR, 'papers')
os.makedirs(PAPERS_DIR, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'

def safe_filename(filename):
    """
    保留原始扩展名，对文件名主体：
    - ASCII 字符走 secure_filename 逻辑
    - 中文等非 ASCII 字符直接保留（去掉路径分隔符等危险字符即可）
    - 若处理后主体为空，则用 UUID 代替
    """
    import uuid, re
    if '.' in filename:
        name, ext = filename.rsplit('.', 1)
        ext = ext.lower()
    else:
        name, ext = filename, ''

    # 去掉路径分隔符和空字节，其余字符保留
    name = re.sub(r'[/\\:\*\?"<>\|]', '_', name).strip()
    if not name:
        name = str(uuid.uuid4())

    return f"{name}.{ext}" if ext else name

def safe_foldername(name):
    """
    文件夹名安全处理：保留中文及常见字符，仅去掉路径分隔符等危险字符。
    """
    import re
    name = re.sub(r'[/\\:\*\?"<>\|]', '_', name).strip()
    return name

def load_modules():
    with model_lock:
        if hasattr(app, '_modules_loaded') and app._modules_loaded:
            return
        
        print("加载业务模块...")
        if BUNDLE_DIR not in sys.path:
            sys.path.insert(0, BUNDLE_DIR)
        
        from data_extraction import extract_data
        from question_answer import analyze_question
        app.extract_data = extract_data
        app.analyze_question = analyze_question
        app._modules_loaded = True
        print("模块加载完成")
        
        try:
            print("\n" + "=" * 50 + "\n预加载嵌入模型...\n" + "=" * 50)
            from question_answer import preload_qa_model
            preload_qa_model()
            print("=" * 50 + "\n✅ 模型预加载完成\n" + "=" * 50 + "\n")
        except Exception as e:
            print(f"⚠️ 模型预加载失败: {e}")

try:
    load_modules()
    print("System initialized successfully")
except Exception as e:
    print(f"System initialization failed: {str(e)}")
    traceback.print_exc()

def deduplicate_requests(f):
    cache = {}
    cache_lock = threading.Lock()
    
    @wraps(f)
    def decorated_function(*args, **kwargs):
        nonlocal cache
        
        request_id = request.headers.get('X-Request-ID', 'unknown')
        current_time = time.time()
        
        with cache_lock:
            if request_id in cache:
                last_time, is_processing = cache[request_id]
                if is_processing:
                    print(f"Request is being processed: {request_id}")
                    return jsonify({
                        'success': False,
                        'message': "Request is being processed, please try again later"
                    })
                if current_time - last_time < 900:
                    print(f"Duplicate request detected: {request_id}")
                    return jsonify({
                        'success': False,
                        'message': "Request duplicate, please try again later"
                    })
            
            cache[request_id] = (current_time, True)
            
            try:
                result = f(*args, **kwargs)
                if request_id in cache:
                    del cache[request_id]
                return result
            except Exception as e:
                if request_id in cache:
                    del cache[request_id]
                raise e
            
    return decorated_function

def register_routes():
    @app.route('/')
    def index():
        return render_template('chat.html')
    
    @app.route('/get_folders', methods=['GET'])
    def get_folders():
        try:
            if not os.path.exists(PAPERS_DIR):
                os.makedirs(PAPERS_DIR)
                return jsonify({
                    'success': True,
                    'folders': []
                })
            
            accessible_folders = [f for f in os.listdir(PAPERS_DIR)
                          if os.path.isdir(os.path.join(PAPERS_DIR, f))]

            from vector_store_manager import get_vector_store_manager
            manager = get_vector_store_manager()
            folders_info = []
            for name in accessible_folders:
                try:
                    info = manager.get_folder_info(name)
                    doc_count = info['file_count'] if info else 0
                except Exception:
                    doc_count = 0
                folders_info.append({'name': name, 'doc_count': doc_count})

            return jsonify({'success': True, 'folders': folders_info})
        except Exception as e:
            print(f"Failed to get folder list: {str(e)}")
            traceback.print_exc()
            return jsonify({
                'success': False,
                'message': f"Failed to get folder list: {str(e)}"
            })

    @app.route('/load_user_documents', methods=['POST'])
    def load_user_documents():
        try:
            from vector_store_manager import get_vector_store_manager
            manager = get_vector_store_manager()
            folder = f"{DEFAULT_USERNAME}(private)"
            info = manager.get_folder_info(folder)
            if info is None:
                return jsonify({'success': True, 'doc_count': 0})
            return jsonify({'success': True, 'doc_count': info['file_count'], 'chunk_count': info['chunk_count']})
        except Exception as e:
            print(f"Failed: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/analyze', methods=['POST'])
    def analyze():
        """数据提取 — 后端直接落库，只返回 record_id + row_count"""
        try:
            data = request.json
            if not data:
                return jsonify({'success': False, 'message': "请求数据为空"})

            folder = str(data.get('folder', ''))
            prompt_id = data.get('prompt_id', '')

            if not folder:
                return jsonify({'success': False, 'message': "请先选择文件夹"})

            custom_prompt = None
            if prompt_id:
                from prompt_store import get_prompt
                p = get_prompt(prompt_id)
                if p:
                    custom_prompt = p['content']
                    print(f"使用自定义提示词: {p['name']}")

            print(f"\n=== 数据提取请求 === 文件夹: {folder}")

            result = app.extract_data(folder, custom_prompt=custom_prompt)

            if result is not None:
                return jsonify({
                    'success': True,
                    'record_id': result['record_id'],
                    'row_count': result['row_count'],
                    'name': result['name']
                })
            else:
                return jsonify({'success': True, 'data': [], 'row_count': 0})

        except Exception as e:
            print(f"数据提取失败: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    # ---- 提示词管理 CRUD ----

    @app.route('/prompts', methods=['GET'])
    def list_prompts_route():
        from prompt_store import list_prompts
        return jsonify({'success': True, 'prompts': list_prompts()})

    @app.route('/prompts', methods=['POST'])
    def create_prompt_route():
        try:
            data = request.json or {}
            name = data.get('name', '').strip()
            content = data.get('content', '').strip()
            description = data.get('description', '').strip()
            if not name:
                return jsonify({'success': False, 'message': '请填写提示词名称'})
            if not content:
                return jsonify({'success': False, 'message': '请填写提示词内容'})
            from prompt_store import create_prompt
            p = create_prompt(name, content, description)
            return jsonify({'success': True, 'prompt': p})
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/prompts/<prompt_id>', methods=['GET'])
    def get_prompt_route(prompt_id):
        from prompt_store import get_prompt
        p = get_prompt(prompt_id)
        if p:
            return jsonify({'success': True, 'prompt': p})
        return jsonify({'success': False, 'message': '提示词不存在'})

    @app.route('/prompts/<prompt_id>', methods=['PUT'])
    def update_prompt_route(prompt_id):
        try:
            data = request.json or {}
            from prompt_store import update_prompt
            p = update_prompt(prompt_id,
                              name=data.get('name'),
                              content=data.get('content'),
                              description=data.get('description'))
            if p:
                return jsonify({'success': True, 'prompt': p})
            return jsonify({'success': False, 'message': '提示词不存在'})
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/prompts/<prompt_id>', methods=['DELETE'])
    def delete_prompt_route(prompt_id):
        from prompt_store import delete_prompt
        ok = delete_prompt(prompt_id)
        return jsonify({'success': ok, 'message': '' if ok else '提示词不存在'})

    @app.route('/download', methods=['POST'])
    def download():
        """旧版下载（保留兼容）"""
        try:
            import pandas as pd
            data = request.json
            if data is None:
                data = {'data': []}
            
            df = pd.DataFrame(data.get('data', []))
            for col in df.columns:
                df[col] = df[col].astype(str)
                df[col] = df[col].replace(['nan', 'None', 'null', 'NaN', 'NULL'], 'N/A')
            
            output = io.StringIO()
            df.to_csv(output, index=False, encoding='utf-8')
            output.seek(0)
            
            return send_file(
                io.BytesIO(output.getvalue().encode('utf-8')),
                mimetype='text/csv',
                as_attachment=True,
                download_name='experiment_data.csv'
            )
        except Exception as e:
            output = io.StringIO()
            output.write('')
            output.seek(0)
            return send_file(
                io.BytesIO(output.getvalue().encode('utf-8')),
                mimetype='text/csv',
                as_attachment=True,
                download_name='experiment_data.csv'
            )

    @app.route('/extraction_records/<record_id>/download', methods=['GET'])
    def download_extraction_record(record_id):
        """直接从服务端文件流式导出 CSV，避免前端全量拉取再发回"""
        try:
            import csv
            from extraction_store import get_record
            r = get_record(record_id)
            if not r:
                return jsonify({'success': False, 'message': '记录不存在'}), 404

            data = r.get('data', [])
            if not data:
                return jsonify({'success': False, 'message': '记录数据为空'}), 404

            columns = list(data[0].keys())

            def generate():
                buf = io.StringIO()
                writer = csv.writer(buf)
                writer.writerow(columns)
                yield buf.getvalue().encode('utf-8-sig')
                buf.seek(0)
                buf.truncate(0)

                for row in data:
                    writer.writerow([str(row.get(c, 'N/A')) for c in columns])
                    yield buf.getvalue().encode('utf-8')
                    buf.seek(0)
                    buf.truncate(0)

            from urllib.parse import quote
            name = r.get('name', 'export').replace(' ', '_')
            encoded_name = quote(f'{name}.csv')
            return Response(
                generate(),
                mimetype='text/csv',
                headers={
                    'Content-Disposition': f"attachment; filename*=UTF-8''{encoded_name}"
                }
            )
        except Exception as e:
            print(f"CSV下载失败: {e}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)}), 500

    @app.route('/answer_question', methods=['POST'])
    @deduplicate_requests
    def answer_question():
        """问题回答 — 按 folder 粒度锁，不同文件夹可并行"""
        try:
            data = request.json
            if not data:
                return jsonify({'success': False, 'message': "请求数据为空"})

            question = data.get('question', '')
            folder = data.get('folder', '')

            if not question:
                return jsonify({'success': False, 'message': "请输入问题"})
            if not folder:
                return jsonify({'success': False, 'message': "请先选择文件夹"})

            print(f"\n=== 问答请求 ===\n问题: {question}\n文件夹: {folder}")

            from question_answer import _get_folder_lock
            with _get_folder_lock(folder):
                df, _ = app.analyze_question(folder, question)

            if df is not None and not df.empty and 'answer' in df.columns:
                return jsonify({'success': True, 'data': df.to_dict('records')})
            else:
                return jsonify({'success': True, 'data': []})

        except Exception as e:
            print(f"问答失败: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})


    @app.route('/create_category', methods=['POST'])
    def create_category():
        try:
            data = request.json
            if not data or 'category' not in data:
                return jsonify({
                    'success': False,
                    'message': "Please provide a category name"
                })
            
            category = safe_foldername(data['category'])
            if not category:
                return jsonify({
                    'success': False,
                    'message': "文件夹名称不能为空"
                })

            category_path = os.path.join(PAPERS_DIR, category)
            if os.path.exists(category_path):
                return jsonify({
                    'success': False,
                    'message': f"文件夹 '{category}' 已存在"
                })
            
            os.makedirs(category_path)
            return jsonify({
                'success': True,
                'message': f"Category '{category}' created successfully",
                'category': category
            })
        except Exception as e:
            print(f"Failed to create category: {str(e)}")
            traceback.print_exc()
            return jsonify({
                'success': False,
                'message': f"Failed to create category: {str(e)}"
            })
    
    @app.route('/delete_folder', methods=['POST'])
    def delete_folder():
        try:
            data = request.json
            if not data or 'folder' not in data:
                return jsonify({'success': False, 'message': '请提供文件夹名称'})

            folder = data['folder']
            folder_path = os.path.join(PAPERS_DIR, folder)
            if not os.path.exists(folder_path):
                return jsonify({'success': False, 'message': f"文件夹 '{folder}' 不存在"})

            import shutil
            shutil.rmtree(folder_path)
            print(f"已删除文件夹: {folder}")
            return jsonify({'success': True, 'message': f"文件夹 '{folder}' 已删除"})
        except Exception as e:
            print(f"删除文件夹失败: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': f"删除失败: {str(e)}"})

    @app.route('/rename_folder', methods=['POST'])
    def rename_folder():
        try:
            data = request.json or {}
            old_name = data.get('old_name', '').strip()
            new_name = safe_foldername(data.get('new_name', '').strip())
            if not old_name or not new_name:
                return jsonify({'success': False, 'message': '请提供旧名称和新名称'})
            if old_name == new_name:
                return jsonify({'success': True, 'new_name': new_name})

            old_path = os.path.join(PAPERS_DIR, old_name)
            new_path = os.path.join(PAPERS_DIR, new_name)
            if not os.path.exists(old_path):
                return jsonify({'success': False, 'message': f"文件夹 '{old_name}' 不存在"})
            if os.path.exists(new_path):
                return jsonify({'success': False, 'message': f"文件夹 '{new_name}' 已存在"})

            from vector_store_manager import get_vector_store_manager
            manager = get_vector_store_manager()
            manager._invalidate_index_cache(old_name)
            with manager._db_init_lock:
                manager._db_initialized.discard(old_name)

            os.rename(old_path, new_path)
            print(f"文件夹已重命名: {old_name} → {new_name}")
            return jsonify({'success': True, 'new_name': new_name})
        except Exception as e:
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/get_folder_files', methods=['GET'])
    def get_folder_files():
        """返回某个文件夹向量库中已存储的文档列表（支持分页和搜索）"""
        folder   = request.args.get('folder', '').strip()
        page     = max(1, int(request.args.get('page', 1)))
        per_page = min(200, max(1, int(request.args.get('per_page', 20))))
        search   = request.args.get('search', '').strip()

        if not folder:
            return jsonify({'success': False, 'message': '请提供文件夹名称'})
        try:
            from vector_store_manager import get_vector_store_manager
            manager = get_vector_store_manager()
            if not manager.folder_has_vector_store(folder):
                return jsonify({
                    'success': True, 'files': [],
                    'total': 0, 'page': 1, 'total_pages': 1
                })
            conn = manager._get_db(folder)
            if search:
                like = f'%{search}%'
                total = conn.execute(
                    'SELECT COUNT(*) FROM documents WHERE title LIKE ?', (like,)
                ).fetchone()[0]
                rows = conn.execute(
                    'SELECT title FROM documents WHERE title LIKE ? ORDER BY doc_id LIMIT ? OFFSET ?',
                    (like, per_page, (page - 1) * per_page)
                ).fetchall()
            else:
                total = conn.execute('SELECT COUNT(*) FROM documents').fetchone()[0]
                rows = conn.execute(
                    'SELECT title FROM documents ORDER BY doc_id LIMIT ? OFFSET ?',
                    (per_page, (page - 1) * per_page)
                ).fetchall()
            conn.close()
            total_pages = max(1, (total + per_page - 1) // per_page)
            return jsonify({
                'success':     True,
                'files':       [{'title': r[0]} for r in rows],
                'total':       total,
                'page':        page,
                'per_page':    per_page,
                'total_pages': total_pages,
            })
        except Exception as e:
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/delete_file', methods=['POST'])
    def delete_file():
        """从向量库删除单个文档（同步更新 SQLite + 重建 FAISS）"""
        try:
            data = request.json or {}
            folder = data.get('folder', '').strip()
            title  = data.get('title',  '').strip()
            if not folder or not title:
                return jsonify({'success': False, 'message': '请提供文件夹和文件名称'})
            from vector_store_manager import get_vector_store_manager
            manager = get_vector_store_manager()
            result = manager.delete_document(folder, title)
            return jsonify(result)
        except Exception as e:
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/rebuild_vector_store', methods=['POST'])
    def rebuild_vector_store():
        try:
            data = request.json
            if not data or 'folder' not in data:
                return jsonify({
                    'success': False,
                    'message': "Please provide a folder name"
                })
            
            folder = data['folder']
            
            folder_path = os.path.join(PAPERS_DIR, folder)
            if not os.path.exists(folder_path):
                return jsonify({
                    'success': False,
                    'message': f"Folder '{folder}' does not exist"
                })
            
            from vector_store_manager import get_vector_store_manager
            print(f"\n{'='*50}")
            print(f"手动重建文件夹 '{folder}' 的向量库...")
            print(f"{'='*50}\n")
            
            manager = get_vector_store_manager()
            result = manager.create_or_update_vector_store(folder, force_rebuild=True)
            
            return jsonify(result)
            
        except Exception as e:
            print(f"Failed to rebuild vector store: {str(e)}")
            traceback.print_exc()
            return jsonify({
                'success': False,
                'message': f"Failed to rebuild vector store: {str(e)}"
            })

    @app.route('/load_documents', methods=['POST'])
    def load_documents():
        """加载文档元信息 — 不再返回 titles 列表"""
        try:
            data = request.json
            if not data or 'folder' not in data:
                return jsonify({
                    'success': False,
                    'message': "Please select a folder"
                })
            
            folder = data['folder']
            
            papers_dir = os.path.join(PAPERS_DIR, folder)
            
            if not os.path.exists(papers_dir):
                return jsonify({
                    'success': False,
                    'message': f"Folder '{folder}' does not exist"
                })
            
            from vector_store_manager import get_vector_store_manager
            manager = get_vector_store_manager()
            info = manager.get_folder_info(folder)
            if info is None:
                return jsonify({'success': False, 'message': f"文件夹 '{folder}' 的向量库不存在，请先上传PDF文件"})
            print(f"文件夹 {folder}: {info['file_count']} 个文档, {info['chunk_count']} 个分块")
            return jsonify({
                'success': True,
                'message': f"成功加载 {info['file_count']} 个文档",
                'doc_count': info['file_count'],
                'chunk_count': info['chunk_count']
            })
        except Exception as e:
            print(f"Failed to load documents: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/upload_files', methods=['POST'])
    def upload_files():
        try:
            if 'folder' not in request.form:
                return jsonify({
                    'success': False,
                    'message': "Please select a folder"
                })
            
            folder = request.form['folder']
            folder_path = os.path.join(PAPERS_DIR, folder)
            
            if not os.path.exists(folder_path):
                return jsonify({
                    'success': False,
                    'message': f"Folder '{folder}' does not exist"
                })
            
            if 'files' not in request.files:
                return jsonify({
                    'success': False,
                    'message': "No files selected"
                })
            
            files = request.files.getlist('files')
            if not files or files[0].filename == '':
                return jsonify({
                    'success': False,
                    'message': "No files selected"
                })
            
            # 预先读取数据库中已有的文档标题，用于重复文件命名
            existing_titles = set()
            try:
                from vector_store_manager import get_vector_store_manager as _get_vsm
                _mgr = _get_vsm()
                if _mgr.folder_has_vector_store(folder):
                    _conn = _mgr._get_db(folder)
                    existing_titles = set(
                        r[0] for r in _conn.execute('SELECT title FROM documents').fetchall()
                    )
                    _conn.close()
            except Exception:
                pass

            def _unique_filename(filename, taken):
                """若 filename 已在 taken 集合中，追加 _1/_2/... 后缀直到唯一"""
                if filename not in taken:
                    return filename
                if '.' in filename:
                    name, ext = filename.rsplit('.', 1)
                else:
                    name, ext = filename, ''
                counter = 1
                while True:
                    candidate = f"{name}_{counter}.{ext}" if ext else f"{name}_{counter}"
                    if candidate not in taken:
                        return candidate
                    counter += 1

            uploaded_count = 0
            uploaded_files = []

            for file in files:
                if file and allowed_file(file.filename):
                    filename = safe_filename(file.filename)
                    # 重命名直到文件名不与数据库标题或当前磁盘文件冲突
                    filename = _unique_filename(filename, existing_titles)
                    while os.path.exists(os.path.join(folder_path, filename)):
                        filename = _unique_filename(filename, existing_titles | {filename})
                    file_path = os.path.join(folder_path, filename)
                    file.save(file_path)
                    existing_titles.add(filename)   # 防止同批次内重复
                    uploaded_count += 1
                    uploaded_files.append(filename)
            
            if uploaded_count == 0:
                return jsonify({
                    'success': False,
                    'message': "No files were successfully uploaded"
                })
            
            try:
                from vector_store_manager import get_vector_store_manager
                print(f"\n{'='*50}")
                print(f"增量更新文件夹 '{folder}' 的向量库（仅处理新文件）...")
                print(f"{'='*50}\n")
                
                manager = get_vector_store_manager()
                result = manager.create_or_update_vector_store(folder, force_rebuild=False)
                
                if result['success']:
                    print(f"✓ 向量库更新成功: {result['message']}")
                    
                    print(f"\n{'='*50}")
                    print(f"删除原始PDF文件...")
                    print(f"{'='*50}\n")
                    
                    for filename in uploaded_files:
                        file_path = os.path.join(folder_path, filename)
                        try:
                            if os.path.exists(file_path):
                                os.remove(file_path)
                                print(f"✓ 已删除: {filename}")
                        except Exception as del_error:
                            print(f"✗ 删除失败 {filename}: {str(del_error)}")
                    
                    processed_dir = os.path.join(folder_path, 'processed')
                    if os.path.exists(processed_dir):
                        try:
                            import shutil
                            shutil.rmtree(processed_dir)
                            print(f"✓ 已删除processed文件夹")
                        except Exception as del_error:
                            print(f"✗ 删除processed文件夹失败: {str(del_error)}")
                    
                    print(f"\n✓ 原始PDF文件已删除，仅保留向量库")
                else:
                    print(f"✗ 向量库更新失败: {result['message']}")
                    print(f"⚠️ 保留原始PDF文件")
            except Exception as e:
                print(f"更新向量库时出错: {str(e)}")
                traceback.print_exc()
                print(f"⚠️ 保留原始PDF文件")
            
            return jsonify({
                'success': True,
                'message': f"Successfully uploaded {uploaded_count} files",
                'uploaded_count': uploaded_count
            })
        except Exception as e:
            print(f"Failed to upload files: {str(e)}")
            traceback.print_exc()
            return jsonify({
                'success': False,
                'message': f"Failed to upload files: {str(e)}"
            })

    # ---- 数据提取结果存储 CRUD ----

    @app.route('/extraction_records', methods=['GET'])
    def list_extraction_records():
        from extraction_store import list_records
        return jsonify({'success': True, 'records': list_records()})

    @app.route('/extraction_records', methods=['POST'])
    def save_extraction_record():
        """保留兼容：前端可手动保存，但提取流程已自动保存"""
        try:
            data = request.json or {}
            name = data.get('name', '').strip()
            folder = data.get('folder', '')
            prompt_name = data.get('prompt_name', '')
            rows = data.get('data', [])
            if not name:
                return jsonify({'success': False, 'message': '请填写记录名称'})
            if not rows:
                return jsonify({'success': False, 'message': '没有可保存的数据'})
            from extraction_store import save_record
            record = save_record(name, folder, prompt_name, rows)
            return jsonify({'success': True, 'record': {
                'id': record['id'],
                'name': record['name'],
                'row_count': record['row_count'],
                'created_at': record['created_at']
            }})
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/extraction_records/<record_id>', methods=['GET'])
    def get_extraction_record(record_id):
        from extraction_store import get_record
        r = get_record(record_id)
        if r:
            page = int(request.args.get('page', 1))
            per_page = int(request.args.get('per_page', 20))
            all_data = r.get('data', [])
            total = len(all_data)
            start = (page - 1) * per_page
            end = start + per_page
            return jsonify({
                'success': True,
                'record': {
                    'id': r['id'],
                    'name': r['name'],
                    'folder': r.get('folder', ''),
                    'prompt_name': r.get('prompt_name', ''),
                    'row_count': r.get('row_count', 0),
                    'columns': r.get('columns', []),
                    'created_at': r.get('created_at', '')
                },
                'data': all_data[start:end],
                'total': total,
                'page': page,
                'total_pages': (total + per_page - 1) // per_page
            })
        return jsonify({'success': False, 'message': '记录不存在'})

    @app.route('/extraction_records/<record_id>', methods=['DELETE'])
    def delete_extraction_record(record_id):
        from extraction_store import delete_record
        ok = delete_record(record_id)
        return jsonify({'success': ok, 'message': '' if ok else '记录不存在'})

    @app.route('/parse_pdf', methods=['POST'])
    def parse_pdf():
        try:
            if 'files' not in request.files:
                return jsonify({'success': False, 'message': '请选择PDF文件'})

            files = request.files.getlist('files')
            if not files or files[0].filename == '':
                return jsonify({'success': False, 'message': '请选择PDF文件'})

            import fitz
            import zipfile
            from vector_store_manager import _extract_page_text_column_aware

            results = []
            for file in files:
                if not file.filename.lower().endswith('.pdf'):
                    continue
                try:
                    pdf_bytes = file.read()
                    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
                    pages_text = []
                    for page in doc:
                        pages_text.append(_extract_page_text_column_aware(page))
                    doc.close()
                    txt_name = os.path.splitext(file.filename)[0] + '.txt'
                    results.append((txt_name, "\n".join(pages_text).strip()))
                except Exception as e:
                    print(f"解析失败 {file.filename}: {e}")

            if not results:
                return jsonify({'success': False, 'message': '没有成功解析的PDF文件'})

            if len(results) == 1:
                txt_name, text = results[0]
                buf = io.BytesIO(text.encode('utf-8'))
                return send_file(buf, mimetype='text/plain', as_attachment=True, download_name=txt_name)
            else:
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
                    for txt_name, text in results:
                        zf.writestr(txt_name, text)
                buf.seek(0)
                return send_file(buf, mimetype='application/zip', as_attachment=True, download_name='parsed_texts.zip')

        except Exception as e:
            print(f"文献解析失败: {str(e)}")
            traceback.print_exc()
            return jsonify({'success': False, 'message': str(e)})

    # ---- 系统设置 ----

    SETTINGS_FIELDS = [
        {'key': 'QA_API_KEY',        'group': 'qa',        'label': 'API 密钥',   'type': 'password'},
        {'key': 'QA_BASE_URL',       'group': 'qa',        'label': 'API 地址',   'type': 'text'},
        {'key': 'QA_MODEL',          'group': 'qa',        'label': '模型名称',   'type': 'text'},
        {'key': 'EXTRACT_API_KEY',   'group': 'extract',   'label': 'API 密钥',   'type': 'password'},
        {'key': 'EXTRACT_BASE_URL',  'group': 'extract',   'label': 'API 地址',   'type': 'text'},
        {'key': 'EXTRACT_MODEL',     'group': 'extract',   'label': '模型名称',   'type': 'text'},
        {'key': 'EMBEDDING_API_KEY', 'group': 'embedding', 'label': 'API 密钥',   'type': 'password'},
        {'key': 'EMBEDDING_BASE_URL','group': 'embedding', 'label': 'API 地址',   'type': 'text'},
        {'key': 'EMBEDDING_MODEL',   'group': 'embedding', 'label': '模型名称',   'type': 'text'},
        {'key': 'EMBEDDING_DIM',     'group': 'embedding', 'label': '向量维度',   'type': 'number'},
    ]

    import config as _cfg_module
    _CONFIG_DEFAULTS = {f['key']: getattr(_cfg_module, f['key']) for f in SETTINGS_FIELDS}

    @app.route('/settings', methods=['GET'])
    def get_settings():
        import config
        result = []
        for f in SETTINGS_FIELDS:
            val = getattr(config, f['key'], '')
            result.append({**f, 'value': str(val)})
        return jsonify({'success': True, 'settings': result})

    @app.route('/settings', methods=['POST'])
    def update_settings():
        try:
            import config
            data = request.json or {}
            updated = []
            for key, value in data.items():
                if not any(f['key'] == key for f in SETTINGS_FIELDS):
                    continue
                if key == 'EMBEDDING_DIM':
                    value = int(value)
                setattr(config, key, value)
                updated.append(key)
            if updated:
                print(f"⚙️ 配置已更新: {', '.join(updated)}")
            return jsonify({'success': True, 'updated': updated})
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)})

    @app.route('/settings/reset', methods=['POST'])
    def reset_settings():
        try:
            import config
            for key, default_val in _CONFIG_DEFAULTS.items():
                setattr(config, key, default_val)
            print("⚙️ 配置已重置为默认值")
            result = []
            for f in SETTINGS_FIELDS:
                val = getattr(config, f['key'], '')
                result.append({**f, 'value': str(val)})
            return jsonify({'success': True, 'settings': result})
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)})

register_routes()

if __name__ == '__main__':
    os.makedirs(PAPERS_DIR, exist_ok=True)
    app.run(
        debug=False,
        host='0.0.0.0',
        port=5000,
        threaded=True
    )
