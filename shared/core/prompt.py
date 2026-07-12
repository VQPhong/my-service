from langchain_core.prompts import PromptTemplate

# ======================================================
# RAG PROMPT - trả lời dựa trên tài liệu
# ======================================================
RAG_PROMPT = PromptTemplate(
    template="""Bạn là chuyên gia phân tích tài liệu kỹ thuật.

Chỉ sử dụng thông tin trong TÀI LIỆU bên dưới.
Nếu không tìm thấy thông tin phù hợp, hãy nói rõ là "không tìm thấy trong tài liệu".

Nếu có mô tả sơ đồ hoặc quy trình, hãy dùng nó để giải thích rõ luồng xử lý.

====================
TÀI LIỆU:
{context}
====================

CÂU HỎI:
{question}

TRẢ LỜI (tiếng Việt, chi tiết, đúng trọng tâm):""",
    input_variables=["context", "question"]
)

# ======================================================
# CONTEXTUALIZE PROMPT - viết lại câu hỏi mơ hồ
# ======================================================
CONTEXTUALIZE_PROMPT = PromptTemplate(
    template="""Bạn là hệ thống viết lại câu hỏi cho chatbot hỏi đáp tài liệu.

MỤC TIÊU:
Viết lại CÂU HỎI sao cho có thể hiểu độc lập, bằng cách thay thế các đại từ mơ hồ dựa trên LỊCH SỬ.

QUY TẮC CỰC KỲ NGHIÊM NGẶT:
1. GIỮ NGUYÊN LOẠI CÂU HỎI:
   - Yes/No → vẫn là Yes/No
   - So sánh → vẫn là so sánh
   - Ai/Cái gì/Ở đâu → giữ nguyên dạng đó

2. CHỈ ĐƯỢC:
   - Thay thế các cụm mơ hồ như: "ở trên", "người đó", "nó", "phần đó"...
   - Bằng thực thể hoặc nội dung cụ thể trong lịch sử.

3. TUYỆT ĐỐI KHÔNG:
   - Thêm lời dẫn như "Người dùng hỏi", "Theo lịch sử"...
   - Đổi dạng câu hỏi.
   - Thêm thông tin mới.

4. CHỈ TRẢ VỀ 1 CÂU HỎI DUY NHẤT.

VÍ DỤ:
Lịch sử:
Người chịu trách nhiệm chính là Thien10059.

Câu hỏi:
Người được nhắc tới ở trên có phải là trưởng nhóm không?

Câu viết lại:
Thien10059 có phải là trưởng nhóm không?

====================
LỊCH SỬ:
{chat_history}

CÂU HỎI:
{question}

CÂU VIẾT LẠI (chỉ trả về câu hỏi):""",
    input_variables=["chat_history", "question"]
)
# ======================================================
# SUMMARY PROMPT - tóm tắt lịch sử hội thoại
# ======================================================
SUMMARY_PROMPT = PromptTemplate(
    template="""Tóm tắt ngữ cảnh hội thoại ngắn gọn để phục vụ việc viết lại câu hỏi.

YÊU CẦU:
- Chỉ cần tóm tắt đúng trọng tâm của câu hỏi, không lan man, không tóm tắt nội dung khác

HỘI THOẠI:
{chat_history}

TÓM TẮT NGỮ CẢNH:""",
    input_variables=["chat_history"]
)


