class ChatSkill:
    def __init__(self, context):
        self.llm = context["llm"]
        self.response_cls = context["response_cls"]
        self.system_prompt = context["bundle"].read_reference("system-prompt.md")

    def run(self, request):
        reply = self.llm.chat([
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": request.text},
        ])
        return self.response_cls(skill="chat", message=reply, data={"safe": True})


def create_skill(context):
    return ChatSkill(context)
