import re


class DrugKnowledgeBase:
    def __init__(self, records):
        self.records = records or []

    def find_by_approval_no(self, approval_no):
        normalized = approval_no.strip().upper()
        for record in self.records:
            if record["approval_no"].upper() == normalized:
                return record
        return None

    def fuzzy_find(self, text):
        hits = []
        for record in self.records:
            fields = [record["name"], record["manufacturer"], record["approval_no"]] + record.get("keywords", [])
            if any(field and field in text for field in fields):
                hits.append(record)
        return hits


class OcrExtractor:
    APPROVAL_PATTERN = re.compile(r"国药准字[HZSBTFJ]\d{8}", re.I)

    def extract(self, request):
        # MVP: 目前只从用户输入文字提取信息；后续这里替换成 OCR 或多模态识别。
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

    def _extract_after_label(self, text, labels):
        for label in labels:
            match = re.search(
                label + r"[:：\s]*([^\n，,。；;]{2,30}?)(?=\s*(药名|名称|品名|厂家|生产企业|生产厂家|国药准字|$))",
                text,
            )
            if match:
                return match.group(1).strip()
        return ""


class DrugCheckSkill:
    def __init__(self, context):
        self.response_cls = context["response_cls"]
        self.kb = DrugKnowledgeBase(context["bundle"].read_json_reference("drug-kb.json"))
        self.safety_copy = context["bundle"].read_reference("safety-copy.md")
        self.ocr = OcrExtractor()

    def run(self, request):
        extracted = self.ocr.extract(request)
        approval_no = extracted["approval_no"]
        matched = self.kb.find_by_approval_no(approval_no) if approval_no else None
        fuzzy_hits = self.kb.fuzzy_find(extracted["raw_text"]) if not matched else []
        risk_level, findings = self._score(extracted, matched, fuzzy_hits)
        message = self._explain(extracted, matched, risk_level, findings)
        return self.response_cls(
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

    def _score(self, extracted, matched, fuzzy_hits):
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

    def _explain(self, extracted, matched, risk_level, findings):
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


def create_skill(context):
    return DrugCheckSkill(context)
