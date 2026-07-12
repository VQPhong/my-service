| Thao tác                                      |
|-----------------------------------------------|
| [<= Quay về file README gốc](../../README.md) |

# Module: internal_chatbot

**Entry point:** `app_modules/internal_chatbot/main.py`

## Mô tả

Module `internal_chatbot` là chatbot hỏi đáp tài liệu nội bộ, sử dụng kỹ thuật RAG (Retrieval-Augmented Generation). Thay vì tìm kiếm thủ công trong file PDF hay Word, người dùng đặt câu hỏi bằng ngôn ngữ tự nhiên và nhận câu trả lời trích xuất trực tiếp từ tài liệu - kèm tên file, chương, điều tham chiếu. Toàn bộ xử lý chạy on-premise qua Ollama, không gửi dữ liệu ra ngoài.

---

## Mục lục

1. [Cài đặt & Chạy](#cài-đặt)
2. [Nguyên lý hoạt động](#nguyên-lý-hoạt-động)
   - 2.1 [Lý thuyết nền tảng](#lý-thuyết-nền-tảng)
   - 2.2 [Pipeline xử lý](#pipeline-xử-lý)
   - 2.3 [Phân loại truy vấn](#phân-loại-truy-vấn)
3. [Cấu hình hệ thống](#cấu-hình-hệ-thống)
4. [API Endpoints](#api-endpoints)
5. [Triển khai Docker](#triển-khai-docker)
6. [Dependencies chính](#dependencies-chính)
7. [Hướng phát triển](#hướng-phát-triển)

---

## Cài đặt

```
pip install -r app_modules/internal_chatbot/requirements.txt
```

> Yêu cầu: FAISS index đã được build tại `shared/db/faiss_index_my-servicee_v9` và Ollama server đang chạy tại `OLLAMA_BASE_URL`.

## Chạy (Local)

```
uvicorn app_modules.internal_chatbot.main:app --reload --port 8003
```

Swagger UI:

```
http://127.0.0.1:8003/docs
```

## Docker

```
docker-compose -f app_modules/internal_chatbot/docker-compose-product.dev.yaml up -d
```

---

## Nguyên lý hoạt động

### Lý thuyết nền tảng

**Mô tả:** Đây là chatbot nội bộ dành cho việc truy vấn dữ liệu dựa trên cơ sở dữ liệu có sẵn (ở đây là tài liệu nội bộ công ty). 

**Vấn đề chatbot thông thường gặp phải:**
Thông thường, một mô hình ngôn ngữ lớn sẽ trả lời dựa trên dữ liệu được sử dụng để huấn luyện, dữ liệu đó có thể outdate và không chứa thông tin tài liệu nội bộ, trong khi đó chi phí để huấn luyện một mô hình ngôn ngữ lớn là rất cao. Chatbot nội bộ này sẽ cung cấp cho mô hình ngôn ngữ lớn ngữ cảnh (nội dung) của tài liệu, qua đó trả lời chính xác, tránh được rủi ro "ảo giác" của mô hình - câu trả lời được đưa ra trông có vẻ hợp lý nhưng sai lệch hoàn toàn so với thực tế.

**Cách hệ thống này giải quyết - kiến trúc RAG (Retrieval Augmented Generation):**
Thay vì để AI "nhớ" tài liệu bằng cách huấn luyện lại một mô hình, hệ thống Chatbot sẽ chia thành hai bước rõ ràng:
1. **Tìm kiếm trước** - khi người dùng hỏi, hệ thống tìm trong kho tài liệu thật những đoạn nội dung liên quan nhất
2. **Trả lời dựa trên tài liệu thật** - AI chỉ được phép trả lời dựa trên nội dung vừa tìm được, không được tự sáng tác

---

**Tại sao tìm kiếm trong tài liệu lại nhanh và chính xác?**

Vấn đề: Kho tài liệu có thể dài hàng nghìn đến hàng trăm nghìn trang, việc tìm thủ công từng từ một sẽ rất chậm và có thể xảy ra vấn đề không hiểu ngữ nghĩa (ví dụ, tìm "nghỉ phép" không ra "leave of absence").

Giải pháp - tìm kiếm theo nghĩa (Semantic Search):
- Toàn bộ tài liệu được đọc và chia nhỏ thành từng đoạn (theo chương, điều, mục)
- Mỗi đoạn được chuyển thành một vector đa chiều bởi AI - những đoạn có ý nghĩa gần nhau thì khoảng cách giữa các vector sẽ gần nhau
- Khi người dùng hỏi, câu hỏi cũng được chuyển thành vector, rồi hệ thống tìm các đoạn tài liệu khoảng cách gần nhất, cho phép tìm kiếm dựa trên mặt ngữ nghĩa thay vì so sánh khớp từ khóa

Ví dụ: Câu hỏi "Tôi muốn xin nghỉ phép" sẽ tìm ra đoạn "Quy định về phép năm của nhân viên" dù không có từ "xin" hay "nghỉ phép" chính xác trong tiêu đề.

---

**Hệ thống hiểu loại câu hỏi để trả lời đúng cách**

Không phải câu hỏi nào cũng cần tìm kiếm trong tài liệu. Hệ thống tự phân loại:

| Loại câu hỏi | Ví dụ | Cách xử lý |
|---|---|---|
| **Hỏi tóm tắt** | "File ISO.30 nói về chủ đề gì?" | Trả lời từ bản tóm tắt đã chuẩn bị sẵn |
| **Hỏi vị trí** | "Điều khoản này nằm ở chương mấy?" | Tìm kiếm + chỉ rõ tên file, chương, điều |
| **Hỏi nội dung** | "Quy trình xử lý sự cố là gì?" | Tìm kiếm + tổng hợp câu trả lời đầy đủ |
| **Không có nội dung** | "Lịch thi đấu bóng đá tuần này là gì?" | Tìm kiếm không có thông tin -> trả về "Không tìm thấy thông tin" |

### Pipeline xử lý

```
Câu hỏi người dùng
        │
        ▼
┌──────────────────────┐
│  Phân loại truy vấn  │  tóm tắt / tìm vị trí / hỏi nội dung
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Chuyển câu hỏi      │  -> mã số ngữ nghĩa (vector)
│  thành mã số         │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Tìm đoạn tài liệu   │  15 đoạn liên quan nhất trong kho
│  liên quan nhất      │
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  Ghép đủ ngữ cảnh    │  Lấy toàn bộ nội dung chương/điều đó
│                      │  (không cắt giữa chừng)
└──────────────────────┘
        │
        ▼
┌──────────────────────┐
│  AI sinh câu trả lời │  Chỉ dựa vào tài liệu vừa tìm được
└──────────────────────┘
        │
        ▼
  Câu trả lời + tên file / chương / điều nguồn
```

---

## Cấu hình hệ thống

Cấu hình khai báo tại `shared/core/internal_chatbot/config.py`:

| Tham số | Giá trị mặc định | Mô tả |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://<host>:<port>` | Ollama server |
| `EMBEDDING_MODEL` | `qwen3-embedding:4b` | Model embedding |
| `LLM_MODEL` | `qwen2.5:7b-instruct` | Model sinh câu trả lời |
| `LLM_TEMPERATURE` | `0.1` | Độ ngẫu nhiên thấp -> câu trả lời ổn định, bám sát tài liệu |
| `FAISS_INDEX_PATH` | `shared/db/faiss_index_my-servicee_v9` | Thư mục chứa FAISS index |
| `MEMORY_WINDOW_K` | `6` | Số lượt hội thoại giữ lại trong context |

---

## API Endpoints

| Method | Path | Mô tả |
|--------|------|-------|
| `POST` | `/chatbotInternal/chatProcessing` | Gửi câu hỏi, nhận câu trả lời từ tài liệu |

**Request body:**
```json
{
  "query": "Quy trình xử lý sự cố bảo mật là gì?"
}
```

**Response:**
```json
{
  "answer": "Theo tài liệu ISO.30_BCTT.pdf, Chương 3, Điều 5..."
}
```

---

## Triển khai Docker

**Build image:**
```bash
docker build -t my-servicey-internal-chatbot -f app_modules/internal_chatbot/Dockerfile .
```

**Chạy production (dùng image registry):**
```bash
docker-compose -f app_modules/internal_chatbot/docker-compose-product.dev.yaml up -d
```

**Build từ source:**
```bash
docker-compose -f app_modules/internal_chatbot/docker-compose.yaml up --build
```

---

## Dependencies chính

| Thư viện | Mục đích |
|---------|---------|
| `langchain-core` | Chuỗi xử lý prompt -> LLM -> output parser |
| `langchain-ollama` | Kết nối Ollama (embedding + chat model) |
| `langchain-community` | FAISS vector store integration |
| `faiss-cpu` | Tìm kiếm vector similarity |
| `fastapi` | REST API server |

---

## Hướng phát triển

Các tính năng dưới đây đang được xem xét để bổ sung, theo hướng tăng độ chính xác và mở rộng phạm vi ứng dụng:

- **Tìm kiếm kết hợp từ khóa + ngữ nghĩa:** Hiện tại hệ thống tìm theo nghĩa, cần tích hợp thêm tìm theo từ khóa chính xác, đặc biệt hữu ích khi người dùng đã có từ khóa trước (Ví dụ, "Điều 5.3.2" hay "ISO-30-BCP") mà việc chỉ tìm theo nghĩa có thể bị bỏ sót.

- **Trả lời theo ý định người dùng:** Đối với dữ liệu cần lấy theo thời gian thực thông qua nguồn dữ liệu / câu hỏi đặc biệt, ví dụ: "Doanh thu của năm 2026 là bao nhiêu", chatbot không thể tìm kiếm và tự suy luận từ cơ sở dữ liệu tài liệu nội bộ, nhưng có thể hiểu được ý định người dùng: "User A đang cần lấy dữ liệu doanh thu". Chatbot sẽ dựa trên ý định này để gọi ra dữ liệu bằng chức năng được lập trình sẵn và đưa ra câu trả lời.

- **Câu trả lời xuất hiện dần (streaming):** Thay vì chờ vài giây rồi câu trả lời hiện ra cùng lúc, hệ thống sẽ hiển thị từng chữ ngay khi AI tạo ra giúp cho trải nghiệm tự nhiên hơn, người dùng thấy hệ thống đang làm việc thay vì màn hình trắng.

- **Tự động cập nhật khi có tài liệu mới:** Hiện nay khi thêm tài liệu mới cần can thiệp kỹ thuật để cập nhật hệ thống. Hướng tiếp theo là giao diện để bộ phận quản lý tài liệu tự upload file mới - hệ thống tự đọc, tự phân chia và đưa vào kho mà không cần lập trình viên.

- **Phân quyền theo phòng ban:** Mỗi phòng ban chỉ được hỏi những tài liệu thuộc phạm vi của mình. Ví dụ: bộ phận kế toán không xem được quy trình R&D mật. Tích hợp với hệ thống tài khoản người dùng sẵn có.

- **Ghi nhớ hội thoại dài hơn:** Hiện tại chatbot nhớ 6 lượt hỏi đáp gần nhất. Hướng tiếp theo là tóm tắt tự động lịch sử hội thoại dài - người dùng có thể tiếp tục cuộc trò chuyện từ hôm trước mà không cần giải thích lại từ đầu.

- **Áp dụng cơ sở dữ liệu đồ thị:** Chatbot hiện tại sẽ không hiểu sự liên kết của thông tin. Việc tìm kiếm theo ngữ nghĩa sẽ trả về thông tin nằm ngoài phạm vi (ví dụ, ở tài liệu A và B đều có đoạn văn bản gần nghĩa, hoặc tài liệu A1 thay thế phiên bản A0 bị outdate). Áp dụng cơ sở dữ liệu đồ thị cho phép tăng khả năng tìm kiếm thông tin chính xác, trực tiếp cải thiện chất lượng câu trả lời của Chatbot. Hướng này đang được nghiên cứu tại module [`graph_chatbot`](../graph_chatbot/README.md).