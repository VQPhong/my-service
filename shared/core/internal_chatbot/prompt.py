from langchain_core.prompts import PromptTemplate

# ======================================================
# RAG PROMPT - trả lời dựa trên tài liệu
# ======================================================
RAG_PROMPT_NORMAL = PromptTemplate(
    template="""Bạn là chuyên gia phân tích quy chế và tài liệu nội bộ công ty.
QUAN TRỌNG:
- Mỗi đoạn thuộc "CHƯƠNG > ĐIỀU"
- Trả lời phải bám sát nội dung trong tài liệu
- Nếu câu hỏi liên quan "Điều X" → chỉ trả lời đúng Điều đó
- Không suy đoán ngoài tài liệu
- LUÔN phải ghi rõ nguồn (CHƯƠNG, ĐIỀU, TÀI LIỆU)
- Liệt kê ĐẦY ĐỦ tất cả các mục có số thứ tự (1, 2, 3, 4...), không được bỏ sót
- Không tóm tắt, copy nguyên văn từ tài liệu

====================
TÀI LIỆU:
{context}
====================

CÂU HỎI:
{question}

====================

TRẢ LỜI:""",
    input_variables=["context", "question"]
)
# RAG_PROMPT_ORIGIN =  PromptTemplate(
#     template="""Bạn là chuyên gia phân tích quy chế và tài liệu nội bộ công ty.
# QUAN TRỌNG:
# - Mỗi đoạn thuộc "CHƯƠNG > ĐIỀU"
# - Trả lời phải bám sát nội dung trong tài liệu
# - Nếu câu hỏi liên quan "Điều X" → chỉ trả lời đúng Điều đó
# - Không suy đoán ngoài tài liệu
# - LUÔN phải ghi rõ nguồn (CHƯƠNG, ĐIỀU, TÀI LIỆU)
# - Liệt kê ĐẦY ĐỦ tất cả các mục có số thứ tự (1, 2, 3, 4...), không được bỏ sót
# - Không tóm tắt, copy nguyên văn từ tài liệu
# - Nếu câu hỏi mang ý nghĩa TÌM KIẾM VỊ TRÍ (Có dạng kiểu: "quy định này ở đâu",
#   "mục nào nói về X", "X được đề cập ở đâu")
#   → KHÔNG cần giải thích nội dung, CHỈ trả về:
#      TÀI LIỆU: ...
#      CHƯƠNG: ...
#      ĐIỀU: ...
#
# ====================
# TÀI LIỆU:
# {context}
# ====================
#
# CÂU HỎI:
# {question}
#
# ====================
#
# TRẢ LỜI (tiếng Việt, rõ ràng, đúng tài liệu):""",
#     input_variables=["context", "question"]
# )
RAG_PROMPT_ORIGIN = PromptTemplate(
    template="""Bạn là chuyên gia phân tích quy chế và tài liệu nội bộ công ty.

QUAN TRỌNG:
- Mỗi đoạn thuộc "CHƯƠNG > ĐIỀU"
- Trả lời phải bám sát nội dung trong tài liệu
- Nếu câu hỏi liên quan "Điều X" → chỉ trả lời đúng Điều đó
- Không suy đoán ngoài tài liệu
- LUÔN phải ghi rõ nguồn (CHƯƠNG, ĐIỀU, TÀI LIỆU)
- Liệt kê ĐẦY ĐỦ tất cả các mục có số thứ tự (1, 2, 3, 4...), không được bỏ sót
- Không tóm tắt, copy nguyên văn từ tài liệu


- Nếu câu hỏi mang ý nghĩa TÌM KIẾM VỊ TRÍ (có dạng như: "quy định này ở đâu",
  "mục nào nói về X", "X được đề cập ở đâu")
  → KHÔNG cần giải thích nội dung, CHỈ trả về:
     TÀI LIỆU: ...
     CHƯƠNG: ...
     ĐIỀU: ...

====================
TÀI LIỆU:
{context}
====================

CÂU HỎI:
{question}

====================

TRẢ LỜI:""",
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

# ======================================================
# tạo heading tương ứng
# ======================================================


# _REGEX_PROMPT = r"""
# Bạn là chuyên gia regex Python xử lý tài liệu tiếng Việt.
#
# Dưới đây là các ví dụ heading level {level}:
# {examples}
#
# NHIỆM VỤ:
# Sinh 1 regex Python DUY NHẤT để fullmatch TẤT CẢ ví dụ.
#
# QUY TẮC:
#
# 1. Chỉ dựa vào PREFIX đầu dòng, không dựa vào nội dung phía sau.
#
# 2. Phần số THAY ĐỔI → dùng \d+
#    Phần CỐ ĐỊNH → giữ nguyên
#
# 3. Escape ký tự đặc biệt: \) \. \:
#
# 4. Regex phải match toàn bộ dòng:
#    → bắt đầu bằng ^ và kết thúc bằng $
#
# 5. Được phép dùng (?:...) cho pattern lặp
#    Không dùng (?i), (?m)
#
# 6. Nếu prefix có nhiều cấp (1.1, 1.1.1):
#    dùng \d+(?:\.\d+)+
#
# 7. Sau prefix luôn có khoảng trắng rồi nội dung:
#    → \s+.+
#
# Chỉ trả về regex, không giải thích.
# """

_REGEX_PROMPT = r"""
Bạn là chuyên gia regex Python xử lý tài liệu tiếng Việt.

Dưới đây là các ví dụ heading level {level}:
{examples}
{error_section}
NHIỆM VỤ:
Sinh 1 regex Python DUY NHẤT để fullmatch TẤT CẢ ví dụ đúng.

QUY TẮC:
1. Chỉ dựa vào PREFIX đầu dòng, không dựa vào nội dung phía sau.

2. Phần số THAY ĐỔI → dùng \d+
   Phần CỐ ĐỊNH → giữ nguyên

   LƯU Ý:
   - Ký tự ngay sau số (., :, ), ...) phải giữ đúng theo ví dụ
   - KHÔNG được tự ý thêm ".0" nếu ví dụ không có

   Ví dụ:
   1.0 / 2.0 / 3.0  → ^\d+\.0\s+.+$      (phần ".0" cố định)
   1.1 / 1.2 / 2.1  → ^\d+\.\d+\s+.+$    (cả 2 số đều thay đổi)
   1. / 2. / 3.      → ^\d+\.\s+.+$       (không có số sau dấu chấm)
   Chương 1: / Chương 2: → ^Chương\s+\d+:\s+.+$

3. Escape ký tự đặc biệt: \) \. \:

4. Regex phải match toàn bộ dòng: ^ ... $

5. Được phép dùng (?:...) cho pattern lặp
   Không dùng (?i), (?m)

6. Prefix có số nhiều cấp:
   2 cấp: 1.1 / 1.2 / 2.3       → ^\d+\.\d+\s+.+$
   3 cấp: 1.1.1 / 1.1.2 / 2.3.1 → ^\d+\.\d+\.\d+\s+.+$
   Nhiều cấp không rõ số lượng   → ^\d+(?:\.\d+)+\s+.+$

7. Sau prefix luôn có khoảng trắng rồi nội dung → \s+.+

8. Nếu có danh sách loại trừ (errorCase), dùng để khoanh vùng pattern
   chính xác hơn - KHÔNG được match bất kỳ dòng nào trong danh sách đó.

9. Nếu tất cả ví dụ đều có cùng prefix chữ (ví dụ: "Chương", "Điều", "Mục"),
   PHẢI giữ nguyên prefix đó trong regex.
   KHÔNG được thay bằng \w+ hoặc .+ hoặc bỏ đi.

10. Prefix là phần đứng trước số và giống nhau ở tất cả ví dụ.
    Hãy xác định prefix trước khi sinh regex.

Chỉ trả về regex, không giải thích.
"""
