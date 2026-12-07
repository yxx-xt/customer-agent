import re


class StreamChunkProcessor:
    """流式输出增量处理器：过滤控制字符，缓冲前导纯空白直到首个可见字符出现"""

    _CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

    def __init__(self) -> None:
        self.emitted_chars: int = 0
        self._has_visible_char: bool = False

    def process(self, raw_piece: str) -> str:
        if not raw_piece:
            return ""
        cleaned = self._CONTROL_RE.sub("", raw_piece)
        if not cleaned:
            return ""

        # 首个可见字符尚未出现前，拦截纯空白片段，避免触发无效流式标记
        if not self._has_visible_char:
            stripped = cleaned.lstrip()
            if not stripped:
                return ""
            self._has_visible_char = True
            self.emitted_chars += len(stripped)
            return stripped

        # 首个可见字符出现后，全量保留空格与换行并实时直通
        self.emitted_chars += len(cleaned)
        return cleaned