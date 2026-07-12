from typing import Dict, Any
from shared.interface.graph_chatbot.chatbot_rule_interface import ChatbotRuleInterface
from shared.manager.neo4j.neo4j_manager import neo4j_manager


class SectionHandler(ChatbotRuleInterface):

    def match(self, user_intent: str, query: str) -> bool:
        return user_intent == "section"

    def execute(self, params: Dict[str, Any]):
        """
        (PoC) Hàm trả về danh sách toàn bộ các bước
        :param params: Danh sách parameter truy vấn
        :return: string.
        """
        driver = neo4j_manager.get_driver("default")

        with driver.session() as session:

            result = session.run("""
                MATCH (s:Section)
                RETURN s.order AS order, s.title AS title
                ORDER BY order
            """)

            steps = [f"Section {r['order']}: {r['title']}" for r in result]

        return "\n".join(steps)