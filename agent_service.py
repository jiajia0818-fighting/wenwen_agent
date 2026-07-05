import json
import os
import re
import sys
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parent
KB_PATH = BASE_DIR / "drug_kb.json"


@dataclass
class AgentRequest:
    text: str = ""
    image_url: str = ""
    user_id: str = ""


@dataclass
class AgentResponse:
    skill: str
    message: str
    data: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "skill": self.skill,
            "message": self.message,
            "data": self.data,
        }


class DeepSeekClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")

    def chat(self, messages: List[Dict[str, str]]) -> str:
        if not self.api_key:
            return self._mock_reply(messages)

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 600,
        }
        request = Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=20) as response:
                result = json.loads(response.read().decode("utf-8"))
            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            return content.strip() or self._mock_reply(messages)
        except (HTTPError, URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError):
            return self._mock_reply(messages)

    def _mock_reply(self, messages: List[Dict[str, str]]) -> str:
        user_message = messages[-1]["content"] if messages else ""
        if "药" in user_message or "批准文号" in user_message:
            return "我可以帮您先核对包装信息，但不能仅凭图片直接断定真假。建议保留包装和购买凭证。"
        return "我在呢。您可以把今天想说的话告诉我，我会帮您整理成家人容易读懂的记录。"


class IntentRouter:
    DRUG_KEYWORDS = ["药", "假药", "批准文号", "国药准字", "保健品", "说明书", "厂家", "有效期"]

    def route(self, request: AgentRequest) -> str:
        if request.image_url:
            return "drug_check"
        if any(keyword in request.text for keyword in self.DRUG_KEYWORDS):
            return "drug_check"
        return "chat"


class ChatSkill:
    def __init__(self, llm: DeepSeekClient):
        self.llm = llm

    def run(self, request: AgentRequest) -> AgentResponse:
        reply = self.llm.chat([
            {
                "role": "system",
                "content": (
                    "你是微信小程序“问问”的家庭陪伴助手。"
                    "语气温和、简短、适合中老年人阅读。"
                    "不要给出诊断或高风险医疗结论。"
                ),
            },
            {"role": "user", "content": request.text},
        ])
        return AgentResponse(skill="chat", message=reply, data={"safe": True})


class DrugKnowledgeBase:
    def __init__(self, path: Path = KB_PATH):
        self.records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def find_by_approval_no(self, approval_no: str) -> Optional[Dict[str, Any]]:
        normalized = approval_no.strip().upper()
        for record in self.records:
            if record["approval_no"].upper() == normalized:
                return record
        return None

    def fuzzy_find(self, text: str) -> List[Dict[str, Any]]:
        hits = []
        for record in self.records:
            fields = [record["name"], record["manufacturer"], record["approval_no"]] + record.get("keywords", [])
            if any(field and field in text for field in fields):
                hits.append(record)
        return hits


class OcrExtractor:
    APPROVAL_PATTERN = re.compile(r"国药准字[HZSBTFJ]\d{8}", re.I)

    def extract(self, request: AgentRequest) -> Dict[str, str]:
        # Prototype:
        # In production, replace this with OCR or multimodal model extraction.
        # For now, text can include manually typed OCR content.
        text = request.text or ""
        approval_match = self.APPROVAL_PATTERN.search(text)
        manufacturer = self._extract_after_label(text, ["厂家", "生产企业", "生产厂家"])
        name = self._extract_after_label(text, ["药名", "名称", "品名"])
        return {
            "raw_text": text,
            "approval_no": approval_match.group(0).upper() if approval_match else "",
            "manufacturer": manufacturer,
            "name": name,
        }

    def _extract_after_label(self, text: str, labels: List[str]) -> str:
        for label in labels:
            match = re.search(
                label + r"[:：\s]*([^\n，,。；;]{2,30}?)(?=\s*(药名|名称|品名|厂家|生产企业|生产厂家|国药准字|$))",
                text,
            )
            if match:
                return match.group(1).strip()
        return ""


class DrugCheckSkill:
    def __init__(self, llm: DeepSeekClient, kb: DrugKnowledgeBase):
        self.llm = llm
        self.kb = kb
        self.ocr = OcrExtractor()

    def run(self, request: AgentRequest) -> AgentResponse:
        extracted = self.ocr.extract(request)
        approval_no = extracted["approval_no"]
        matched = self.kb.find_by_approval_no(approval_no) if approval_no else None
        fuzzy_hits = self.kb.fuzzy_find(extracted["raw_text"]) if not matched else []
        risk_level, findings = self._score(extracted, matched, fuzzy_hits)
        message = self._explain(extracted, matched, risk_level, findings)
        return AgentResponse(
            skill="drug_check",
            message=message,
            data={
                "risk_level": risk_level,
                "extracted": extracted,
                "matched": matched,
                "fuzzy_hits": fuzzy_hits[:3],
                "findings": findings,
            },
        )

    def _score(
        self,
        extracted: Dict[str, str],
        matched: Optional[Dict[str, Any]],
        fuzzy_hits: List[Dict[str, Any]],
    ) -> tuple:
        findings = []

        if not extracted["approval_no"]:
            findings.append("没有识别到清晰的“国药准字”批准文号")
            return "unknown", findings

        if not matched:
            findings.append("批准文号没有在当前知识库中匹配到")
            if fuzzy_hits:
                findings.append("药名或厂家存在相似记录，但批准文号未确认")
            return "high_attention", findings

        if extracted["manufacturer"] and extracted["manufacturer"] not in matched["manufacturer"]:
            findings.append("包装上的厂家与知识库记录不完全一致")
            return "medium_attention", findings

        if extracted["name"] and extracted["name"] not in matched["name"]:
            findings.append("包装上的药名与知识库记录不完全一致")
            return "medium_attention", findings

        findings.append("批准文号在知识库中有匹配记录")
        return "low_attention", findings

    def _explain(
        self,
        extracted: Dict[str, str],
        matched: Optional[Dict[str, Any]],
        risk_level: str,
        findings: List[str],
    ) -> str:
        risk_text = {
            "low_attention": "目前看信息匹配度较高，但仍不能仅凭图片断定一定是真药。",
            "medium_attention": "有部分信息不一致，建议先不要服用，找药师或正规医院确认。",
            "high_attention": "风险较高，建议不要服用，并保留包装和购买凭证。",
            "unknown": "图片或文字信息不足，暂时无法判断，请补拍批准文号、厂家和药名。",
        }[risk_level]

        matched_text = ""
        if matched:
            matched_text = f"\n匹配记录：{matched['name']}，{matched['manufacturer']}，{matched['spec']}。"

        return "\n".join([
            risk_text,
            matched_text,
            "我看到的关键信息：",
            f"- 批准文号：{extracted['approval_no'] or '未识别'}",
            f"- 药名：{extracted['name'] or '未识别'}",
            f"- 厂家：{extracted['manufacturer'] or '未识别'}",
            "核验提示：",
            *[f"- {item}" for item in findings],
        ])


class WenwenAgent:
    def __init__(self):
        llm = DeepSeekClient()
        kb = DrugKnowledgeBase()
        self.router = IntentRouter()
        self.skills = {
            "chat": ChatSkill(llm),
            "drug_check": DrugCheckSkill(llm, kb),
        }

    def run(self, request: AgentRequest) -> AgentResponse:
        intent = self.router.route(request)
        return self.skills[intent].run(request)


class AgentHttpHandler(BaseHTTPRequestHandler):
    agent = WenwenAgent()

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/" or path.endswith("/health"):
            self._send_json({"ok": True, "service": "wenwen-python-agent"})
            return
        self._send_json({"ok": False, "message": "not found"}, status=404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != "/" and not path.endswith("/agent"):
            self._send_json({"ok": False, "message": "not found"}, status=404)
            return

        expected_secret = os.getenv("PYTHON_AGENT_SECRET", "")
        received_secret = self.headers.get("X-Agent-Secret", "")
        if expected_secret and received_secret != expected_secret:
            self._send_json({"ok": False, "message": "unauthorized"}, status=401)
            return

        parsed_url = urlparse(self.path)
        query = parse_qs(parsed_url.query)
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            body = json.loads(raw_body)
            request = AgentRequest(
                text=body.get("text") or query.get("text", [""])[0],
                image_url=body.get("image_url") or query.get("image_url", [""])[0],
                user_id=body.get("user_id") or query.get("user_id", [""])[0],
            )
            response = self.agent.run(request).to_dict()
            self._send_json(response)
        except Exception as error:
            self._send_json({
                "ok": False,
                "skill": "unknown",
                "message": str(error) or "python agent error",
                "data": {},
            }, status=500)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve() -> None:
    host = os.getenv("PYTHON_AGENT_HOST", "0.0.0.0")
    port = int(os.getenv("PYTHON_AGENT_PORT") or os.getenv("PORT") or "8787")
    server = ThreadingHTTPServer((host, port), AgentHttpHandler)
    print(f"wenwen-python-agent listening on http://{host}:{port}/agent")
    server.serve_forever()


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        serve()
        return

    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
    text = sys.argv[2] if len(sys.argv) > 2 else ""
    image_url = sys.argv[3] if len(sys.argv) > 3 else ""
    request = AgentRequest(text=text, image_url=image_url if mode == "drug" else "")
    response = WenwenAgent().run(request)
    print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
