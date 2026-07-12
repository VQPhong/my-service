# Skill Index - my-servicey Service

Mỗi skill là một file prompt template đặt tại `.claude/commands/<tên>.md`.
Khi gõ `/tên-skill [args]` trong Claude Code, nội dung file sẽ được inject vào conversation với `$ARGUMENTS` thay bằng args.

---

## Đọc trước khi dùng skill

| Tình huống | Tài liệu cần đọc trước |
|---|---|
| Chưa quen cấu trúc project, không biết đặt code mới vào đâu | **[`project_structure.md`](project_structure.md)** |
| Thêm tầng mới chưa có trong project (manager, engine, repository mới) | [`project_structure.md`](project_structure.md) - mục *Dependency direction* |
| Tạo module camera mới, không rõ dùng `DetectionManager` hay `ZoneAbsenceManager` | [`project_structure.md`](project_structure.md) - mục *shared/manager/* |
| Thêm loại DB mới | [`project_structure.md`](project_structure.md) - mục *shared/db/* |
| Không chắc code thuộc `services/` hay `utils/` hay `engine/` | [`project_structure.md`](project_structure.md) - mục *Chọn tầng khi thêm code mới* |

---

## Khi nào dùng skill nào?

### Thêm module mới (`new_module/`)

| Tình huống | Skill | File |
|---|---|---|
| Cần đóng gói module lên Docker (lần đầu) | `/new-module-docker` | `new_module/docker.md` |
| Cần viết / chuẩn hóa README cho module | `/new-module-readme` | `new_module/readme.md` |
| Tạo module camera giám sát mới từ đầu | `/new-camera-module` | `new_camera_module.draft.md` |
| Thêm loại AI detection mới vào pipeline | `/new-detector` | `new_module/detector.md` |

### Thêm tính năng vào module có sẵn (`new_route/`)

| Tình huống | Skill | File |
|---|---|---|
| Thêm API endpoint mới (schema + router + đăng ký) | `/new-route` | `new_route/route.md` |

### Agent Gateway

| Tình huống | Skill | File |
|---|---|---|
| Thêm agent mới (BaseAgent hoặc ReActAgent + migration seed) | `/new-agent` | `new_agent.md` |

---

## Quy tắc đặt tên file skill

- File đã sẵn sàng dùng: đặt tại `new_module/<tên>.md`, `new_route/<tên>.md`
- File nháp / chưa kiểm chứng: đuôi `.draft.md`, đặt thẳng ở `skill_docs/`
- Khi nháp đã ổn định → rename bỏ `.draft`, chuyển vào folder phù hợp và copy sang `.claude/commands/`

---

## Cách deploy skill vào Claude Code

```bash
# Copy skill đã hoàn thiện vào thư mục commands của project
cp skill_docs/new_module/docker.md    .claude/commands/new-module-docker.md
cp skill_docs/new_module/readme.md    .claude/commands/new-module-readme.md
cp skill_docs/new_module/detector.md  .claude/commands/new-detector.md
cp skill_docs/new_route/route.md      .claude/commands/new-route.md
cp skill_docs/new_agent.md            .claude/commands/new-agent.md
```

Sau đó dùng `/new-module-docker <tên_module> <port>` hoặc `/new-agent <agent_key> <mô tả>` trực tiếp trong Claude Code.
