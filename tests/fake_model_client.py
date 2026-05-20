from __future__ import annotations

import json

from app.llm.model_client import ModelClientError


class FakeModelClient:
    configured = True
    chat_model_name = "fake-chat"
    embedding_model_name = "fake-embedding"

    def __init__(self, *, invalid_expansion_json: bool = False, hyde_should_fail: bool = False) -> None:
        self.invalid_expansion_json = invalid_expansion_json
        self.hyde_should_fail = hyde_should_fail

    def chat_completion(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 400,
    ) -> str:
        _ = (system_prompt, temperature, max_tokens)
        if "输出 JSON schema" in user_prompt:
            if self.invalid_expansion_json:
                return "not a json payload"
            query = self._extract_query(user_prompt)
            return json.dumps(self._expansion_for_query(query), ensure_ascii=False)

        if self.hyde_should_fail:
            raise ModelClientError("fake hyde failure")
        query = self._extract_query(user_prompt)
        return self._hyde_for_query(query)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _extract_query(self, prompt: str) -> str:
        marker = "用户问题："
        if marker not in prompt:
            return prompt.strip()
        return prompt.split(marker, maxsplit=1)[-1].strip()

    def _expansion_for_query(self, query: str) -> dict:
        q = query.strip()
        if "服务器挂了" in q:
            expanded = [
                "服务不可用 故障排查",
                "后端服务超时 请求失败",
                "Kubernetes 集群异常 节点告警",
                "SRE 基础设施 故障响应",
                "P0 故障 升级处理",
            ]
            keywords = ["服务不可用", "Kubernetes", "故障升级"]
            intent = "troubleshooting"
        elif "黑客攻击" in q:
            expanded = [
                "安全事件 应急响应",
                "入侵检测 漏洞处置",
                "DDoS SQL注入 防护",
                "WAF 告警 证据保全",
                "安全团队 升级流程",
            ]
            keywords = ["黑客攻击", "入侵", "安全事件"]
            intent = "incident_response"
        elif "机器学习模型出问题" in q:
            expanded = [
                "AI 模型 故障排查",
                "模型推理 延迟 GPU 异常",
                "推荐系统 效果下降 回滚",
                "特征服务 故障 排查",
                "算法服务 On-Call 升级",
            ]
            keywords = ["模型", "GPU", "推荐系统"]
            intent = "troubleshooting"
        else:
            expanded = [q]
            keywords = []
            intent = "unknown"
        return {"intent": intent, "expanded_queries": expanded, "keywords": keywords}

    def _hyde_for_query(self, query: str) -> str:
        if "黑客攻击" in query:
            return "发现可疑入侵或攻击流量时，先隔离受影响主机，检查WAF与IDS告警，保全日志证据，评估数据泄露范围，按安全事件流程升级并通知安全团队。"
        if "机器学习模型出问题" in query:
            return "模型服务异常时，先看推理延迟和错误率，检查GPU利用率与显存，确认特征服务和模型版本变更，必要时回滚到稳定模型并执行升级。"
        if "服务器挂了" in query:
            return "服务不可用时先确认监控告警范围，检查后端实例与Kubernetes集群状态，排查依赖链路超时与资源瓶颈，执行限流降级并按P0流程升级。"
        return "按值班SOP执行故障确认、影响评估、初步止损、升级沟通与复盘。"

    def _embed_one(self, text: str) -> list[float]:
        t = text.casefold()
        backend = self._score(
            t,
            ["后端", "服务", "outofmemoryerror", "oom", "超时", "jvm", "pod", "gateway", "redis", "mysql"],
        )
        sre = self._score(
            t,
            ["sre", "kubernetes", "k8s", "etcd", "ingress", "服务器", "集群", "基础设施", "notready", "apiserver"],
        )
        security = self._score(
            t,
            ["安全", "黑客", "攻击", "入侵", "漏洞", "ddos", "sql注入", "恶意", "waf", "ids"],
        )
        ai = self._score(
            t,
            ["ai", "机器学习", "模型", "推荐", "搜索", "gpu", "推理", "tensorflow", "pytorch", "特征"],
        )
        cdn = self._score(t, ["cdn", "dns", "负载均衡", "route53", "cloudflare", "bgp"])
        db = self._score(t, ["数据库", "dba", "mysql", "postgresql", "mongodb"])
        return [backend, sre, security, ai, cdn, db, 1.0]

    def _score(self, text: str, keywords: list[str]) -> float:
        score = 0.0
        for kw in keywords:
            if kw in text:
                score += 1.0
        return score

