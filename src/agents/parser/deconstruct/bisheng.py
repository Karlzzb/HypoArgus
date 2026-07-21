"""Bisheng 客户端：文档 OCR / 切分 / 向量存储的统一入口。

从 final_v04.py 摘出 upload_file / preview_file / get_preview_result。
可靠性修复：
  - _post_with_retry：502/503/504 + 连接异常自动重试（3 次），避免 Bisheng 抽风直接崩。
  - preview_and_fetch：只 preview+轮询、不上传，配合 segment_node 把 presigned 存进 state
    跨轮复用，避免每轮重复上传同一个文件。
  - get_preview_result：轮询 10→20（40s 窗口）；status 异常(None)但 chunks 已就绪也认完成。
"""
from __future__ import annotations

import json
import time

import requests


class BishengError(RuntimeError):
    pass


class BishengClient:
    def __init__(self, base_url: str, auth_cookie: str, model_id: str = "12"):
        self.base_url = base_url.rstrip("/")
        self.cookie = auth_cookie
        self.model_id = model_id
        self._presigned_cache: dict[str, str] = {}  # file_path -> presigned url（实例级，兜底）

    _TRANSIENT_STATUS = {502, 503, 504}  # 瞬时错误，重试可自愈

    def _post_with_retry(self, do_request, *, attempts: int = 3, delay: int = 2, what: str = "请求"):
        """对瞬时错误（502/503/504 + 连接异常）自动重试，避免 Bisheng 抽风直接崩整轮。"""
        resp = None
        for i in range(attempts):
            try:
                resp = do_request()
            except requests.RequestException as e:
                if i < attempts - 1:
                    print(f"     ⚠️ {what}连接异常 {e}，重试 {i+1}/{attempts-1}…", flush=True)
                    time.sleep(delay)
                    continue
                raise BishengError(f"{what}连接异常: {e}") from e
            if resp.status_code in self._TRANSIENT_STATUS and i < attempts - 1:
                print(f"     ⚠️ {what} HTTP {resp.status_code}，重试 {i+1}/{attempts-1}…", flush=True)
                time.sleep(delay)
                continue
            return resp
        return resp

    # ---------- 上传 ----------
    def upload_file(self, kb_id: str, file_path: str) -> str:
        url = f"{self.base_url}/api/v1/knowledge/upload/{kb_id}"

        def _do():
            with open(file_path, "rb") as f:
                files = {"file": (file_path.rsplit("/", 1)[-1], f, "application/octet-stream")}
                return requests.post(url, files=files, headers={"Cookie": self.cookie})

        resp = self._post_with_retry(_do, what="upload")
        if resp.status_code != 200:
            raise BishengError(f"upload HTTP {resp.status_code}: {resp.text}")
        data = resp.json().get("data", {})
        presigned = data.get("file_path")
        if not presigned:
            raise BishengError("upload 响应无 file_path")
        return presigned

    def _ensure_uploaded(self, kb_id: str, file_path: str) -> str:
        if file_path not in self._presigned_cache:
            self._presigned_cache[file_path] = self.upload_file(kb_id, file_path)
        return self._presigned_cache[file_path]

    # ---------- 预览切分 ----------
    def preview_file(
        self,
        kb_id: str,
        file_path: str,
        separator: list[str],
        separator_rule: list[str],
        chunk_size: int,
        chunk_overlap: int,
        retain_images: bool = True,
    ) -> str:
        url = f"{self.base_url}/api/v1/knowledge/preview"
        payload = {
            "cache": False,
            "knowledge_id": str(kb_id),
            "file_list": [{"file_path": file_path, "excel_rule": {
                "slice_length": 10, "append_header": True,
                "header_start_row": 1, "header_end_row": 1,
            }}],
            "separator": separator,
            "separator_rule": separator_rule,
            "chunk_size": str(chunk_size),
            "chunk_overlap": str(chunk_overlap),
            "retain_images": retain_images,
            "enable_formula": True,
            "force_ocr": True,
            "fileter_page_header_footer": True,
        }
        resp = self._post_with_retry(
            lambda: requests.post(
                url,
                headers={"Content-Type": "application/json", "Cookie": self.cookie},
                data=json.dumps(payload),
            ),
            what="preview",
        )
        if resp.status_code != 200:
            raise BishengError(f"preview HTTP {resp.status_code}: {resp.text}")
        data = resp.json().get("data", {})
        pid = data.get("preview_file_id")
        if not pid:
            raise BishengError("preview 响应无 preview_file_id")
        return pid

    # ---------- 轮询取结果 ----------
    def get_preview_result(
        self, preview_file_id: str, max_attempts: int = 20, interval: int = 2
    ) -> dict:
        url = f"{self.base_url}/api/v1/knowledge/preview/status"
        for i in range(max_attempts):
            resp = requests.get(
                url,
                headers={"Cookie": self.cookie},
                params={"preview_file_id": preview_file_id},
            )
            if resp.status_code != 200:
                time.sleep(interval)
                continue
            data = resp.json().get("data", {}) or {}
            status = data.get("status")
            inner = data.get("data", {}) or {}
            chunks = inner.get("chunks") or data.get("chunks")
            # 显式 completed，或 status 异常(None)但 chunks 已就绪 → 都算完成
            if status == "completed" or (chunks and len(chunks) > 0):
                return {"chunks": chunks or [], "abstract": inner.get("abstract", "")}
            if status == "failed":
                raise BishengError("preview 处理失败")
            print(f"     …Bisheng 处理中 [{i+1}/{max_attempts}] status={status}", flush=True)
            time.sleep(interval)
        raise BishengError("preview 等待超时")

    # ---------- 只 preview+轮询（不上传，配合 presigned 跨轮复用）----------
    def preview_and_fetch(self, kb_id: str, presigned: str, params: dict, retain_images: bool = True) -> list[dict]:
        pid = self.preview_file(
            kb_id, presigned,
            separator=params["separator"],
            separator_rule=params["separator_rule"],
            chunk_size=params["chunk_size"],
            chunk_overlap=params["chunk_overlap"],
            retain_images=retain_images,
        )
        result = self.get_preview_result(pid)
        chunks = result.get("chunks", [])
        for idx, c in enumerate(chunks):
            meta = c.get("metadata", {}) or {}
            c["chunk_id"] = str(meta.get("chunk_index", idx))
        return chunks

    # ---------- 对外门面（上传+preview+轮询）----------
    def segment_document(self, kb_id: str, file_path: str, params: dict) -> list[dict]:
        """上传（复用）→ 预览切分 → 轮询，返回 chunks[{chunk_id, text, metadata}]。"""
        presigned = self._ensure_uploaded(kb_id, file_path)
        return self.preview_and_fetch(kb_id, presigned, params)
