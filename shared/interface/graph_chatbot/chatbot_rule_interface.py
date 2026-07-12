from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class ChatbotRuleInterface(ABC):

    @abstractmethod
    def match(self, user_intent: str, query: str) -> bool:
        """Return True nếu case này xử lý được"""

    @abstractmethod
    def execute(self, params: Dict[str, Any]) -> Optional[str]:
        """Return context string"""