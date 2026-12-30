# Tiến độ Lab 1 DDM501

File này để cả nhóm biết phần nào đã xong, phần nào cần làm tiếp. Làm xong việc nào thì đánh dấu, ghi kết quả thật và ghi tên mình vào mục Nhật ký.

**Hạn nộp:** 1 tuần sau buổi lab (điền ngày: ......)

## Tóm tắt

| Phần | Điểm | Trạng thái |
|---|---|---|
| Model | 25% | Xong |
| API | 25% | Xong |
| Docker | 20% | Xong |
| Test | 20% | Xong |
| Tài liệu | 10% | Gần xong, bảng Team thiếu GitHub và đóng góp của Phú, Quân |

## Đã làm

| Việc | File | Đã kiểm tra |
|---|---|---|
| Train model SVD | `scripts/train_model.py` | RMSE 0.9350, MAE 0.7372 (5-fold); chạy lại ra cùng trọng số |
| Nạp model, dự đoán | `app/model.py` | User 196, phim 242 ra 3.58; thiếu file, file hỏng đều báo lỗi rõ |
| Kiểm tra dữ liệu vào, ra | `app/schemas.py` | ID rỗng, thiếu, sai kiểu, quá 50 ký tự bị từ chối (422) |
| `/predict`, `/predict/batch` | `app/main.py` | Gọi bằng `curl` ra đúng 200, 422, 503 |
| Test | `tests/test_api.py` | 51 test qua hết, phủ 96% code |
| README | `README.md` | Cài và chạy không dùng Docker trên một bản sao sạch: được |

Đã kiểm tra trên macOS (chip ARM) với Python 3.12 và 3.10, và trong Docker (Python 3.10). Chưa thử trên Windows hay chip Intel/AMD.

## Việc còn lại và kết quả kiểm tra

### 1. Docker (20%): xong

Đã có `Dockerfile`, `docker-compose.yml`, `.dockerignore`. Đã build và kiểm tra ngày 30/12/2026 (dùng cổng 8001 trên máy, vì cổng 8000 đang bận):

- [x] Build và chạy: `docker compose up -d --build`
- [x] Đợi khoảng 30 giây, `docker compose ps` phải ghi `healthy` (thực tế khoảng 6 giây)
- [x] Gọi thử, phải ra 3.58 (đúng 3.58):

  ```bash
  curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"user_id": "196", "movie_id": "242"}'
  ```

- [x] Mở http://localhost:8000/docs (mới gọi bằng `curl`, trả về 200)
- [x] Thử trường hợp thiếu model. Sau khoảng 2 phút `docker ps` phải ghi `unhealthy` (thực tế khoảng 65 giây):

  ```bash
  docker compose run -d --name thu-loi -e MODEL_PATH=/khong/co.pkl api
  docker ps
  docker rm -f thu-loi
  ```

Model train bằng Python 3.12 nạp được bình thường trong image Python 3.10. Chạy 51 test bên trong container cũng qua hết.

### 2. Train lại model bằng Python 3.10: xong

Để model khớp với môi trường trong Docker.

- [x] `python scripts/train_model.py` trong venv Python 3.10: file model giống hệt file đang có (cùng SHA-1), nên không cần commit lại
- [x] Nếu RMSE, MAE hoặc điểm ví dụ khác đi thì sửa trong README: không đổi (0.9350, 0.7372, 3.58, 3.84)
- [x] Chạy lại `pytest tests/ -v --cov=app`: 51 test qua hết, phủ 96%

### 3. Hoàn thiện và nộp

- [ ] Điền bảng Team trong README (đã có đủ tên; còn thiếu GitHub và đóng góp của Phú, Quân)
- [x] Clone repo sang thư mục mới, làm lại từ đầu theo README: cả hai cách (có và không dùng Docker) đều chạy được
- [ ] Mời tài khoản GitHub của thầy vào repo
- [ ] Nộp link repo

## Bắt đầu làm tiếp

1. Clone repo, làm theo mục "Quick Start with Docker" hoặc "Installation without Docker" trong README.
2. Tạo nhánh riêng cho phần mình làm, xong thì mở pull request vào `main`.

Trên Windows nên làm trong WSL2 (Ubuntu 22.04 có sẵn Python 3.10) và để code trong thư mục home của Ubuntu, không để ở ổ `C:`. Nếu cài gói lỗi `Read timed out` thì do mạng, chạy lại là được.

## Quyết định đã chốt

- `scikit-surprise` dùng 1.1.4 thay cho 1.1.3 của starter, để tránh rủi ro khi biên dịch.
- Commit file `models/svd_model.pkl` vì đề yêu cầu nộp. Repo để private, vì file này chứa dữ liệu rating mà giấy phép MovieLens không cho phân phối lại.
- User hoặc phim lạ vẫn trả 200 với điểm mặc định của model, không báo lỗi.
- Không sửa `/health` vì starter ghi "DO NOT MODIFY". Endpoint này trả 200 cả khi model chưa nạp, nên health check của Docker đọc thêm nội dung trả về.
- Không làm Redis và Prometheus vì không có điểm.

## Nhật ký

| Ngày | Người làm | Việc đã làm |
|---|---|---|
| 29/12/2026 | Quang | Model, API, test, README; viết file Docker (chưa build) |
| 30/12/2026 | Truong | Build và kiểm tra Docker; train lại bằng Python 3.10; chạy lại README từ bản clone mới |
