"""
Embedding API 封装模块
通过 SiliconFlow API 调用远程 Embedding 模型，替代本地 SentenceTransformer。

[优化] 错误分类：4xx（401/400）不重试，只对 5xx/超时/429 重试
[优化] 重试加随机抖动（jitter），避免并发重试风暴
"""

import time
import random
import requests
import numpy as np
import config

_NON_RETRYABLE_STATUS = {400, 401, 403, 404, 422}


def _call_embedding_api(texts, max_retries=3):
    url = config.EMBEDDING_BASE_URL.rstrip('/') + '/embeddings'
    headers = {
        "Authorization": f"Bearer {config.EMBEDDING_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": config.EMBEDDING_MODEL,
        "input": texts
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)

            if resp.status_code in _NON_RETRYABLE_STATUS:
                raise RuntimeError(
                    f"Embedding API 返回不可重试错误 {resp.status_code}: {resp.text[:300]}"
                )

            resp.raise_for_status()
            data = resp.json()
            embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
            return embeddings

        except RuntimeError:
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                base_wait = 2 ** attempt
                jitter = random.uniform(0, base_wait * 0.5)
                wait = base_wait + jitter
                print(f"⚠️ Embedding API 调用失败 (第{attempt+1}次)，{wait:.1f}s 后重试: {e}")
                time.sleep(wait)
            else:
                raise RuntimeError(f"Embedding API 调用失败（已重试{max_retries}次）: {e}") from e


def embed_texts(texts, batch_size=64, normalize=False):
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.array([], dtype='float32')

    texts = [t if t and t.strip() else " " for t in texts]

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = _call_embedding_api(batch)
        all_embeddings.extend(batch_embeddings)

    result = np.array(all_embeddings, dtype='float32')

    if normalize and result.size > 0:
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms[norms == 0] = 1
        result = result / norms

    return result


def embed_query(text, normalize=False):
    result = embed_texts([text], normalize=normalize)
    return result[0]
