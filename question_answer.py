import os
import threading
from collections import defaultdict
from datetime import datetime 
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain.tools.retriever import create_retriever_tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.embeddings import Embeddings
import pandas as pd

import config

# 按 folder 粒度锁，不同文件夹的问答可并行
_folder_locks = defaultdict(threading.Lock)
_folder_locks_guard = threading.Lock()


def _get_folder_lock(folder):
    with _folder_locks_guard:
        return _folder_locks[folder]


def _remove_orphan_references(text: str) -> str:
    """
    扫描正文中实际出现的行内引用标记 [N]，
    把参考文献列表里没有对应行内标记的条目删除，
    然后对剩余编号重新连续编号（[1][2][4] → [1][2][3]）。
    若删完后参考文献区为空，则连标题一起移除。
    """
    import re

    # 找参考文献区起始行（兼容纯文本、Markdown 加粗 **...**、标题 ## ... 等格式）
    ref_section = re.search(
        r'\n\s*(?:#{1,4}\s*)?(?:\*{1,2})?\s*(?:References|参考文献)\s*(?:\*{1,2})?\s*\n',
        text, re.IGNORECASE
    )
    if not ref_section:
        return text

    body = text[:ref_section.start()]
    refs_block = text[ref_section.start():]

    # 正文中实际出现的编号集合（只取正文部分，排除参考文献区的 [N]）
    inline_nums = set(int(n) for n in re.findall(r'\[(\d+)\]', body))

    if not inline_nums:
        return body.rstrip()

    # 逐行过滤参考文献，保留编号在 inline_nums 里的条目
    ref_lines = refs_block.split('\n')
    kept_entries = []   # 每条 = (old_num, [行列表])
    header_lines = []   # 参考文献标题行等
    current_num = None
    current_entry = []

    def flush(num, entry):
        if num is not None and num in inline_nums and entry:
            kept_entries.append((num, entry))

    for line in ref_lines:
        m = re.match(r'^\s*\[(\d+)\]', line)
        if m:
            flush(current_num, current_entry)
            current_num = int(m.group(1))
            current_entry = [line]
        else:
            if current_num is not None:
                current_entry.append(line)
            else:
                header_lines.append(line)

    flush(current_num, current_entry)

    if not kept_entries:
        return body.rstrip()

    # 按 old_num 排序，建立旧编号 → 新编号的映射
    kept_entries.sort(key=lambda x: x[0])
    old_to_new = {old: new + 1 for new, (old, _) in enumerate(kept_entries)}

    def replace_ref(m_obj):
        n = int(m_obj.group(1))
        return f'[{old_to_new[n]}]' if n in old_to_new else m_obj.group(0)

    # 重新编号正文
    new_body = re.sub(r'\[(\d+)\]', replace_ref, body)

    # 重新编号参考文献条目
    new_ref_lines = list(header_lines)
    for old_num, lines in kept_entries:
        new_num = old_to_new[old_num]
        for i, line in enumerate(lines):
            if i == 0:
                new_ref_lines.append(re.sub(r'^\s*\[\d+\]', f'[{new_num}]', line, count=1))
            else:
                new_ref_lines.append(line)

    return new_body + '\n'.join(new_ref_lines)


def preload_qa_model():
    """预加载（API 模式无需本地模型，验证 API 连通性）"""
    from embedding_api import embed_query
    try:
        print("🚀 验证 Embedding API 连通性...")
        embed_query("test")
        print("✅ Embedding API 连通正常")
    except Exception as e:
        print(f"⚠️ Embedding API 连通测试失败: {e}")


class APIEmbeddings:
    """通过 SiliconFlow API 获取 Embedding 向量"""

    def embed_documents(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        processed = [t for t in texts if t and isinstance(t, str)]
        if not processed:
            return []
        from embedding_api import embed_texts
        embeddings = embed_texts(processed)
        return [e.tolist() for e in embeddings]

    def embed_query(self, text):
        from embedding_api import embed_query as _embed_query
        embedding = _embed_query(text)
        return embedding.tolist()


class SequentialIdMap:
    """O(1) 内存的 id 映射代理，替代 {i: str(i) for i in range(n)} 巨型字典"""

    def __init__(self, n):
        self._n = n

    def __getitem__(self, key):
        k = int(key)
        if 0 <= k < self._n:
            return str(k)
        raise KeyError(key)

    def __len__(self):
        return self._n

    def __contains__(self, key):
        try:
            k = int(key)
            return 0 <= k < self._n
        except (ValueError, TypeError):
            return False

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def analyze_question(folder, question, chat_history=None):
    if chat_history is None:
        chat_history = []
    print("=" * 50)
    print("📝 开始分析问题")
    print("=" * 50)
    print(f"📝 问题: {question}")
    print(f"📁 文件夹: {folder}")
    print(f"📅 开始时间: {datetime.now().strftime('%H:%M:%S')}")
    
    try:
        if not folder:
            print("❌ 错误：未指定文件夹")
            return pd.DataFrame([{"answer": "错误：未指定文件夹，无法进行问题回答"}]), chat_history
        
        print("\n" + "=" * 30)
        print("📦 使用文件夹向量库")
        print("=" * 30)
        
        from vector_store_manager import get_vector_store_manager
        manager = get_vector_store_manager()
        
        if not manager.folder_has_vector_store(folder):
            print(f"❌ 文件夹 '{folder}' 的向量库不存在")
            return pd.DataFrame([{"answer": f"错误：文件夹 '{folder}' 的向量库不存在，请先上传PDF文件"}]), chat_history
        
        index, metadata = manager.load_vector_store(folder)
        if index is None or metadata is None:
            print("❌ 加载向量库失败")
            return pd.DataFrame([{"answer": "错误：加载向量库失败"}]), chat_history
        
        print(f"✅ 向量库加载成功 ({metadata['file_count']} 个文件, {metadata['chunk_count']} 个分块)")
        
        from langchain.schema import Document
        import numpy as np
        
        class CustomEmbeddings(Embeddings):
            def __init__(self):
                self.api_embeddings = APIEmbeddings()
            def embed_documents(self, texts):
                return self.api_embeddings.embed_documents(texts)
            def embed_query(self, text):
                return self.api_embeddings.embed_query(text)
        
        embedding_function = CustomEmbeddings()
        
        from langchain_community.vectorstores.faiss import FAISS as LangChainFAISS

        class LazyDocstore:
            def __init__(self, mgr, fld):
                self._mgr = mgr
                self._fld = fld
            def search(self, doc_id):
                idx = int(doc_id)
                text, title = self._mgr.get_chunk_by_faiss_idx(self._fld, idx)
                return Document(page_content=text, metadata={"source": title})

        docstore = LazyDocstore(manager, folder)
        index_to_docstore_id = SequentialIdMap(index.ntotal)
        
        vector = LangChainFAISS(
            embedding_function=embedding_function,
            index=index,
            docstore=docstore,
            index_to_docstore_id=index_to_docstore_id
        )
        
        print("✅ 向量存储创建成功（懒加载模式，按需从数据库读取）")
        
        print("\n" + "=" * 30)
        print("🔍 步骤3: 创建检索器和工具")
        print("=" * 30)
        
        print("📡 创建基础检索器...")
        retriever = vector.as_retriever(search_kwargs={"k": 10})
        print("✅ 基础检索器创建成功")
        
        print("🤖 创建多查询检索器...")
        llm = ChatOpenAI(
            model=config.QA_MODEL,
            openai_api_key=config.QA_API_KEY,
            openai_api_base=config.QA_BASE_URL,
            temperature=0.01, 
            timeout=180
        )
        print("✅ LLM 创建成功")
        
        retriever_MQ = MultiQueryRetriever.from_llm(retriever=retriever, llm=llm)
        print("✅ 多查询检索器创建成功")
        
        print("🛠️  创建检索工具...")
        retriever_tool = create_retriever_tool(
            retriever_MQ,
            "literature_search",
            "Search for information about input questions. For any questions, you must use this tool to retrieve relevant literature or context!"
        )
        
        tools = [retriever_tool]
        print("✅ 检索工具创建成功")
    
        print("\n" + "=" * 30)
        print("🧠 步骤4: 第一步 - 问题分解")
        print("=" * 30)
        
        print("📝 创建 breakdown prompt...")
        breakdown_prompt = ChatPromptTemplate.from_messages([
            ("system", '''
            You are an expert in your field. Your task is to answer the user's question professionally.
            Consider all relevant aspects to reach a comprehensive answer, but focus on scientific facts and methodology.
            Your job is to search for information in the literature and identify the key aspects that answer the input question.
            Make sure you are directly answering the subject of the input question (e.g., method, definition, components, mechanism), and use appropriate terminology.
            '''),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        print("✅ breakdown prompt 创建成功")

        print("🤖 创建 breakdown agent...")
        agent_breakdown = create_openai_functions_agent(llm, tools, breakdown_prompt)
        agent_breakdown_executor = AgentExecutor(agent=agent_breakdown, tools=tools, verbose=True, reduce_k_below_max_tokens=True, handle_parsing_errors=True)
        print("✅ breakdown agent 创建成功")
        
        print("🚀 执行 breakdown agent...")
        print("⏳ 正在等待 API 响应...")
        breakdown_a = agent_breakdown_executor.invoke({"input": question, 'chat_history': []})
        thoughts = breakdown_a['output']
        print("✅ 第一步完成")
        print(f"💭 分解结果: {thoughts[:100]}...")

        print("\n" + "=" * 30)
        print("🧠 步骤5: 第二步 - 步骤分析")
        print("=" * 30)
        
        print("📝 创建 step prompt...")
        step_prompt = ChatPromptTemplate.from_messages([
            ("system", '''
            You are an expert in your field. Your task is to answer the user's question professionally.
            You are given steps toward answering a question in your field.
            - Informative: Provide detailed insights, using the most relevant facts and figures.
            - Correct: Ensure factual accuracy in every aspect of your response.
            - Knowledgeable: Demonstrate a deep understanding of the subject, including advanced concepts and recent developments.
            - Holistic: Offer a well-rounded perspective, considering various facets of the topic.
            - Simple: Be as concise as possible while meeting the above requirements.
            Guidelines:
            - Stay On Topic: Focus solely on the query. Avoid unrelated content.
            Before responding, take a moment to center yourself. Breathe deeply, and proceed with a step-by-step analytical approach, ensuring your expertise is clear and engaging.
            '''),
            MessagesPlaceholder(variable_name="chat_history"),
            ("user", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        print("✅ step prompt 创建成功")

        print("🤖 创建 step agent...")
        agent_step = create_openai_functions_agent(llm, tools, step_prompt)
        agent_step_executor = AgentExecutor(agent=agent_step, tools=tools, verbose=True, reduce_k_below_max_tokens=True, handle_parsing_errors=True)
        print("✅ step agent 创建成功")
        
        print("🚀 执行 step agent...")
        print("⏳ 正在等待 API 响应...")
        thought = agent_step_executor.invoke({"input": "To address the question " + question + ", we will first analyze a variety of aspects laid out for you. " + thoughts + "Your answer should involve professional terminology, make sure every point is factual and correct.", 'chat_history': []})
        thoughts += thought['output']
        print("✅ 第二步完成")
        print(f"💭 分析结果: {thought['output'][:100]}...")

        print("\n" + "=" * 30)
        print("📚 步骤6: 检索相关文档")
        print("=" * 30)
        
        chat_history = [HumanMessage(content=question), AIMessage(content=thought['output'])]
        print("✅ 对话历史更新完成")

        print("🔍 开始检索相关文档...")
        print("⏳ 正在检索...")
        related_docs = retriever.invoke(question)
        print(f"✅ 检索完成，找到 {len(related_docs)} 个相关文档")

        print("\n" + "=" * 30)
        print("📝 步骤7: 第三步 - 引用增强")
        print("=" * 30)
        
        try:
            print("📝 准备引用增强...")
            chunk_labels = [chr(65 + i) if i < 26 else f"A{i-25}" for i in range(len(related_docs))]
            context = "\n\n".join([f"Chunk {chunk_labels[i]}:\n{doc.page_content}\nSource: {doc.metadata.get('source', 'Unknown file')}" for i, doc in enumerate(related_docs)])
            print(f"📄 上下文准备完成，长度: {len(context)} 字符")
            print("🔗 创建 citation prompt...")
            citation_prompt = ChatPromptTemplate.from_messages([
                ("system",
                "You are an academic assistant specializing in literature-based citation. "
                "Your task is to enhance the user's draft answer by inserting explicit inline citations that directly reflect the provided original text chunks.\n\n"
                "IMPORTANT: The draft answer may be written in Chinese while the text chunks are in English. "
                "You must perform cross-language matching: identify claims in the Chinese answer that are semantically equivalent to statements in the English chunks, then insert [N] markers directly into the Chinese answer text at those exact positions.\n\n"
                "The text chunks are labeled with LETTERS (Chunk A, Chunk B, …). You must assign your own NUMERIC citation numbers [1], [2], [3], … — do NOT reuse the chunk letters as citation labels.\n\n"
                "STRICT RULES:\n"
                "1. Only cite when the relevant information appears verbatim or has a clear semantic equivalent in the provided chunks, even across languages. Do not fabricate citations.\n"
                "2. Insert citations as inline numeric markers (e.g., [1], [2]) immediately after the claim they support, keeping the original language of the answer intact.\n"
                "3. The first chunk you cite gets number [1], the second different chunk you cite gets [2], and so on. Numbers MUST start from 1 and be consecutive with NO gaps.\n"
                "4. **CONSISTENCY RULE**: Every [N] in the reference list MUST appear at least once inline in the answer. Every inline [N] MUST have a matching entry in the reference list. No orphan references allowed.\n"
                "5. In the reference list, for each citation provide: the full supporting paragraph/sentences from the chunk, and the source file name.\n"
                "6. If no chunk clearly supports a given statement, leave it uncited rather than inventing a reference.\n"
                "7. Do not force every sentence to have a citation—only add citations where there is a clear and direct connection to the original text.\n"
                "8. **TOPIC MISMATCH RULE**: If the answer and ALL provided chunks are on completely different topics with no substantive overlap, output the answer exactly as-is with NO reference list and NO inline citations whatsoever. Do not attempt to force irrelevant citations."
                ),
                ("user",
                "Answer:\n"
                "{answer}\n\n"
                "Citable original text chunks:\n"
                "{context}\n\n"
                "First, judge whether the answer and the chunks share the same topic. "
                "If they are completely unrelated in subject matter, output the answer unchanged with no citations and no reference list. "
                "Otherwise, rewrite the answer by inserting explicit inline citations (e.g., [1], [2]) at claims that are directly supported by the text chunks. "
                "Then, at the end, list ONLY the citations that were actually used inline, with the supporting text and source file name. "
                "Before outputting, verify: every [N] in the answer body has a matching entry in the reference list, and vice versa—no orphan references."
                ),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ])
            print("✅ citation prompt 创建成功")

            print("🔗 创建 citation chain...")
            citation_chain = LLMChain(llm=llm, prompt=citation_prompt)
            print("✅ citation chain 创建成功")
            
            print("🚀 执行 citation chain...")
            print("⏳ 正在等待 API 响应...")
            citation_result = citation_chain.invoke({
                "answer": thought['output'],
                "context": context,
                "agent_scratchpad": []
            })
            
            final_answer = citation_result['text'] if 'text' in citation_result else citation_result
            final_answer = _remove_orphan_references(final_answer)
            print("✅ 第三步完成")
            print(f"📝 最终答案长度: {len(final_answer)} 字符")
            
        except Exception as e:
            print(f"❌ [Citation Agent Error] {e}")
            final_answer = thought['output']
            print("⚠️  使用未引用的答案作为最终结果")

        print("\n" + "=" * 30)
        print("📝 步骤8: 完成处理")
        print("=" * 30)

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=final_answer))
        print("✅ 对话历史更新完成")
        answer_data = {
            "answer": final_answer
        }
        
        print("\n" + "=" * 50)
        print("🎉 所有步骤完成！")
        print("=" * 50)
        print(f"📅 完成时间: {datetime.now().strftime('%H:%M:%S')}")
        print(f"📝 返回结果长度: {len(final_answer)} 字符")
        
        return pd.DataFrame([answer_data]), chat_history
        
    except Exception as e:
        print(f"\n❌ 分析问题时出错: {str(e)}")
        print(f"📅 错误时间: {datetime.now().strftime('%H:%M:%S')}")
        return pd.DataFrame([{"answer": f"分析问题时出错: {str(e)}"}]), chat_history
