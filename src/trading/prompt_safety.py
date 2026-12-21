class PromptTextSanitizer:
    @staticmethod
    def clean(text: str) -> str:
        if not text:
            return ""
        clean = text.replace("---", "-").replace("###", "").replace("##", "").replace("#", "")
        for keyword in ("System:", "User:", "Assistant:", "<USER_REQUEST>", "</USER_REQUEST>"):
            clean = clean.replace(keyword, "")
        clean = "".join(ch for ch in clean if ch in ("\n", "\r", "\t") or (ord(ch) >= 32 and ord(ch) != 127))
        return clean.strip()

    @staticmethod
    def one_line(text: str) -> str:
        return " ".join(PromptTextSanitizer.clean(text).split())
