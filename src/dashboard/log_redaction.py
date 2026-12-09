
import re

_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Za-z0-9_]*(?:api[_-]?key|secret|token|password|passwd|pwd|"
    r"private[_-]?key|authorization))\b(\s*[=:]\s*)([\"']?)([^\s\"',;]{8,})\3"
)
_SECRET_PREFIX = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_AUTHORIZATION_VALUE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/\-]{8,}=*")
_DISCORD_TOKEN = re.compile(r"\b[MNO][\w-]{23}\.[\w-]{6}\.[\w-]{27}\b")
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)


class LogRedactor:
    @classmethod
    def apply(cls, text: str) -> str:
        if not text:
            return text
        redacted = _SECRET_ASSIGNMENT.sub(r"\1\2\3[redacted]\3", text)
        redacted = _SECRET_PREFIX.sub("sk-[redacted]", redacted)
        redacted = _AUTHORIZATION_VALUE.sub(r"\1 [redacted]", redacted)
        redacted = _DISCORD_TOKEN.sub("[redacted discord token]", redacted)
        return _PRIVATE_KEY.sub("[redacted private key]", redacted)
