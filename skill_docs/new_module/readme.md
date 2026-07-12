# Skill: /new-module-readme

Tạo hoặc chuẩn hóa `README.md` cho module `$ARGUMENTS` (format: `<module_name>`).

Ví dụ: `/new-module-readme blog_chatbot`

---

## Hướng dẫn thực hiện

Đọc `app_modules/<module_name>/main.py` và các file liên quan để hiểu module làm gì trước khi viết.
Tham chiếu `app_modules/ppe_camera/README.md` hoặc `app_modules/zone_monitor_camera/README.md` cho style.

---

## Cấu trúc bắt buộc

```
| [<= Quay về file README gốc](../../README.md) |

# Module: <module_name>

**Entry point:** `app_modules/<module_name>/main.py`

## Mô tả
## Mục lục
## Cài đặt
## Nguyên lý hoạt động
   ### Lý thuyết nền tảng
   ### Kiến trúc Pipeline
   ### <section đặc thù của module>
## Cấu hình
## API Endpoints
## <section đặc thù: Kết quả đầu ra / Cơ sở dữ liệu / ...>
## Dependencies chính
## Hướng phát triển
```

---

## Quy tắc nội dung

### Phần "Lý thuyết nền tảng"
- Viết cho **người không có nền tảng kỹ thuật** - họ cần thuyết trình cho người khác
- Dùng **ẩn dụ cụ thể**: "tờ giấy trong suốt", "thủ thư", "người giám sát"
- Giải thích *tại sao* cần kỹ thuật đó, không chỉ *kỹ thuật là gì*
- Tránh thuật ngữ kỹ thuật không giải thích: YOLO, RAG, FAISS phải được diễn giải

### Phần "Hướng phát triển"
- Tập trung **giá trị vận hành**: tiết kiệm thời gian, giảm rủi ro, hỗ trợ quyết định
- Không liệt kê tính năng kỹ thuật thuần túy
- Mỗi bullet: **[Tên tính năng]:** Hiện tại... → Hướng tiếp theo là...

### Cấu hình
- Nguồn cấu hình camera/lịch chạy: **luôn tham chiếu SSMS**, không hardcode giá trị thời gian
- Đọc qua `shared/repository/ssms/camera_repo.py`

---

## Conventions style

| Vị trí | Ký hiệu |
|--------|---------|
| Prose / table cell | `→` (Unicode arrow) |
| Bên trong code block (ASCII diagram) | `->` (giữ nguyên) |
| Box drawing | `┌──────┐` / `└──────┘` (ký tự box-drawing, không dùng `-`) |
| Pipeline diagram | dùng `│`, `▼`, `├─`, `└─` |

---

## Checklist trước khi hoàn thành

- [ ] Back-link về README gốc ở dòng đầu
- [ ] Mục lục có anchor link đúng
- [ ] Không có thông tin hardcode (port, thời gian) - dùng config variable hoặc tham chiếu SSMS
- [ ] API table đầy đủ và đúng với code thực tế
- [ ] Dependencies table khớp với requirements.txt
- [ ] Không có `->` trong prose/table (chỉ cho phép trong code block)
- [ ] Box diagram dùng `┌──────┐` không phải `┌------┐`
