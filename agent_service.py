import json
import os
import sys
import importlib.util
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parent
SKILLS_DIR = BASE_DIR / "skills"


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


class SkillBundle:
    def __init__(self, name: str, path: Path):
        self.name = name
        self.path = path
        self.instructions = self._read_optional(path / "SKILL.md")
        self.references_path = path / "references"
        self.script_path = path / "scripts" / "skill.py"

    def read_reference(self, filename: str) -> str:
        return self._read_optional(self.references_path / filename)

    def read_json_reference(self, filename: str) -> Any:
        content = self.read_reference(filename)
        return json.loads(content) if content else None

    def _read_optional(self, path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""


class SkillLoader:
    def __init__(self, skills_dir: Path = SKILLS_DIR):
        self.skills_dir = skills_dir

    def load(self, name: str, context: Dict[str, Any]) -> Any:
        bundle = SkillBundle(name=name, path=self.skills_dir / name.replace("_", "-"))
        if not bundle.script_path.exists():
            raise FileNotFoundError(f"skill script not found: {bundle.script_path}")

        module_name = f"wenwen_skill_{name}"
        spec = importlib.util.spec_from_file_location(module_name, bundle.script_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load skill: {name}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        skill_context = dict(context)
        skill_context["bundle"] = bundle
        return module.create_skill(skill_context)


class IntentRouter:
    def __init__(self, drug_keywords: List[str]):
        self.drug_keywords = drug_keywords

    def route(self, request: AgentRequest) -> str:
        if request.image_url:
            return "drug_check"
        if any(keyword in request.text for keyword in self.drug_keywords):
            return "drug_check"
        return "chat"


class WenwenAgent:
    def __init__(self):
        llm = DeepSeekClient()
        loader = SkillLoader()
        context = {
            "llm": llm,
            "response_cls": AgentResponse,
        }
        drug_bundle = SkillBundle("drug_check", SKILLS_DIR / "drug-check")
        drug_keywords = drug_bundle.read_json_reference("intent-keywords.json") or []
        self.router = IntentRouter(drug_keywords)
        self.skills = {
            "chat": loader.load("chat", context),
            "drug_check": loader.load("drug_check", context),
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
