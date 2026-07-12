from typing import List, Optional, Dict, Any
from shared.interface.graph_chatbot.chatbot_rule_interface import ChatbotRuleInterface


class RuleEngine:

    def __init__(self, rules: List[ChatbotRuleInterface]):
        self.rules = rules

    def run(self, user_intent: str, query: str, params: Dict[str, Any]) -> Optional[str]:

        for rule in self.rules:
            if rule.match(user_intent, query):
                return rule.execute(params)

        return None