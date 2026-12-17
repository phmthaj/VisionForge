# VisionForge

VisionForge là nền tảng computer vision đang phát triển cho các thử nghiệm object detection có kiểm soát. Dự án bao gồm xử lý dataset, YOLO và RT-DETR, đánh giá, gap analysis, data mining, refinement có người kiểm duyệt, quản lý experiment và workflow DEFT.

## 1. Chuẩn bị môi trường

Hướng dẫn dưới đây dùng Linux hoặc WSL, Python 3.11 và Codex CLI đã cài đặt, đăng nhập. Job chạy nền hiện hướng tới Linux/WSL. Chạy các lệnh tại thư mục dự án:

```bash
cd /duong-dan/toi/VisionForge
python -m pip install -e '.[agent,detection,mining]'
```

Dùng môi trường Python riêng và cài bản PyTorch phù hợp GPU/CUDA của máy nếu muốn train bằng GPU. Lệnh sau giúp kiểm tra GPU mà PyTorch nhận được:

```bash
python -c 'import torch; print("CUDA:", torch.cuda.is_available()); print("GPUs:", torch.cuda.device_count())'
```

Lần đầu chạy có thể cần tải model weights. Dataset, checkpoints và artifacts không nằm trong repository; cần đủ dung lượng đĩa để lưu dataset được export và kết quả training.

## 2. Đặt dataset ở đâu?

Có thể đặt dataset ở bất kỳ đường dẫn nào mà máy chạy MCP đọc được. Để dễ bắt đầu, tạo `datasets/my_dataset/` trong dự án. Ví dụ dataset YOLO:

```text
datasets/my_dataset/
├── data.yaml
├── images/
│   ├── train/
│   │   ├── image001.jpg
│   │   └── image002.jpg
│   └── val/
│       └── image003.jpg
└── labels/
    ├── train/
    │   ├── image001.txt
    │   └── image002.txt
    └── val/
        └── image003.txt
```

Mỗi ảnh cần file `.txt` cùng tên. Mỗi dòng là `class_id x_center y_center width height`, với tọa độ và kích thước chuẩn hóa trong khoảng 0–1. Class ID bắt đầu từ 0 và phải khớp với `names`. Ảnh đã được xác nhận không có vật thể cần file nhãn rỗng; mặc định loader báo lỗi nếu thiếu file nhãn. Không tự coi ảnh chưa được gán nhãn là ảnh background.

Ví dụ `datasets/my_dataset/data.yaml`:

```yaml
format: yolo
dataset_id: my_dataset_v1
path: .
train: images/train
val: images/val
names:
  0: person
  1: car
```

`format: yolo` là trường VisionForge cần để chọn loader. `path: .` trỏ tới thư mục chứa `data.yaml`; các đường dẫn `train` và `val` tính từ dataset root. Workflow yêu cầu cả hai tập `train` và `val`. Hãy chia hai tập độc lập trước khi train. Với WSL, dùng đường dẫn Linux như `/mnt/c/Users/.../datasets/my_dataset/data.yaml` trong prompt, không dùng đường dẫn Windows `C:\\...`.

Có thể kiểm tra loader trước khi mở Codex:

```bash
python - <<'PY'
from visionforge.tasks.object_detection.data import load_dataset, validate_dataset

dataset = load_dataset('datasets/my_dataset/data.yaml')
print('Dataset:', dataset.dataset_id)
print('Train:', len(dataset.get_split('train')), 'Val:', len(dataset.get_split('val')))
print('Validation:', validate_dataset(dataset).to_summary())
PY
```

VisionForge có các loader cho định dạng khác; ví dụ cấu hình nằm trong `examples/demo_all_loaders.py`. Nếu đã có canonical dataset JSON của VisionForge, workflow cũng có thể nhận đường dẫn JSON đó. Không dùng trực tiếp COCO JSON thông thường như canonical JSON. Khi chạy baseline, không cần candidate pool.

## 3. Kết nối Codex CLI với VisionForge

Từ thư mục gốc dự án, trong môi trường Python đã cài dependencies:

```bash
codex mcp add visionforge -- bash "$(pwd)/.codex/run-visionforge-mcp.sh"
codex mcp get visionforge
codex
```

Lệnh đầu chỉ cần chạy một lần cho cấu hình Codex; nếu di chuyển dự án, cập nhật lại đường dẫn MCP. Trong Codex, kiểm tra `/mcp` để xác nhận server `visionforge` đã kết nối. Mở Codex từ thư mục dự án để dùng skill [.agents/skills/visionforge-detection/SKILL.md](.agents/skills/visionforge-detection/SKILL.md). Nếu vừa thay đổi code MCP, khởi động lại Codex để nạp server mới.

Script MCP dùng Python hiện tại nếu có dependencies; nếu không, nó thử môi trường micromamba tên `visionforge`. Nếu server không khởi động, kiểm tra đúng môi trường và chạy lại lệnh cài đặt ở bước 1. Nếu Codex báo model không được tài khoản hỗ trợ, chọn model có sẵn cho tài khoản trong Codex rồi thử lại; đây là cấu hình Codex, không phải lỗi dataset.

## 4. Prompt mẫu: chạy baseline

Thay đường dẫn dataset bằng đường dẫn thực tế, sau đó dán vào Codex:

```text
Dùng $visionforge-detection và VisionForge MCP để chạy thử object detection:
- Dataset: /duong-dan/toi/VisionForge/datasets/my_dataset/data.yaml
- Model: yolo11n, họ yolo.
- KPI: map50 >= 0.70.
- Chỉ chạy baseline 1 epoch; max_rounds = 0 và max_epochs_per_round = 1.
- Dùng GPU cuda:0 nếu có; nếu không có GPU hãy báo tôi trước khi train.
- Tạo workflow, gửi run_until_blocked bằng submit_job để chạy nền.
- Trả về workflow_id và job_id, không polling liên tục.
- Khi job kết thúc, báo KPI chính thức, trạng thái và checkpoint nếu có.
```

Ví dụ trên chỉ là smoke test, không đảm bảo đạt KPI. Có thể yêu cầu họ `rtdetr` với model đã đăng ký, nhưng RT-DETR vẫn cần được kiểm thử training thực tế trên môi trường của bạn. Sau khi có ID, có thể hỏi tiếp trong Codex:

```text
Kiểm tra trạng thái và log gần nhất của job JOB_ID thuộc workflow WORKFLOW_ID.
Nếu đã xong, cho tôi KPI chính thức, checkpoint và lý do dừng.
```

## 5. Theo dõi tiến độ

Mở terminal thứ hai tại thư mục dự án, dùng cùng môi trường Python và thay ID:

```bash
PYTHONNOUSERSITE=1 python -m visionforge.agent.monitor --workflow WORKFLOW_ID
```

Thêm `--job JOB_ID` để theo dõi một job cụ thể hoặc `--once` để xem một lần. Nhấn `Ctrl+C` chỉ dừng monitor, không dừng job. Monitor hiển thị sự kiện workflow, log job và các tool call qua VisionForge MCP; không hiển thị suy luận nội bộ của LLM hay tool ngoài MCP này. Telemetry không lưu nguyên văn tham số và kết quả tool; sự kiện từ trước khi có telemetry không thể khôi phục.

Theo mặc định, trạng thái lưu tại `artifacts/visionforge.db`; dataset export, checkpoints và reports nằm dưới `artifacts/`. Các thư mục này không được commit lên GitHub. Nếu dùng biến `VISIONFORGE_DB` để đổi database của MCP, truyền cùng đường dẫn cho monitor bằng `--database /duong-dan/visionforge.db`.

## 6. Refinement và dữ liệu bổ sung

Để chạy vòng cải thiện sau baseline, chuẩn bị một candidate pool riêng, chẳng hạn:

```text
datasets/my_pool/
├── data.yaml
└── images/pool/
```

Ví dụ `datasets/my_pool/data.yaml`:

```yaml
format: yolo
dataset_id: candidate_pool_v1
path: .
pool: images/pool
names:
  0: person
  1: car
```

Danh sách class và ID phải phù hợp với dataset gốc. Pool có thể chứa ảnh chưa có label; các ảnh này vẫn phải được con người kiểm tra và gán/duyệt annotation trước khi đưa vào training. Workflow hiện cần `pool_path` để lập kế hoạch refinement; baseline `max_rounds = 0` không cần pool.

Prompt ví dụ:

```text
Dùng $visionforge-detection tạo workflow với dataset
/duong-dan/toi/VisionForge/datasets/my_dataset/data.yaml và candidate pool
/duong-dan/toi/VisionForge/datasets/my_pool/data.yaml.
Dùng yolo11n, KPI map50 >= 0.70, baseline 1 epoch, tối đa 1 vòng
refinement và 2 epochs mỗi vòng. Chạy nền bằng submit_job. Khi tới planning,
phân tích gap report và đề xuất kế hoạch trong budget. Khi cần review,
tạo template và chờ tôi kiểm tra annotation; không tự phê duyệt.
```

Workflow có thể dừng tại `planning` hoặc `awaiting_review` dù job chạy nền đã hoàn tất. Sau khi người dùng kiểm tra annotation và cung cấp file review, Codex có thể submit review rồi tiếp tục workflow. Các vòng lặp dùng validation split; so sánh kết quả cần giữ protocol đánh giá tương thích.

## 7. Ví dụ Python và kiểm thử

`examples/demo_deft_workflow.py` cung cấp các lệnh tạo, chạy, lập kế hoạch, review và xem kết quả workflow. Để chạy bộ test:

```bash
python -m pip install -e '.[agent,detection,mining,dev]'
python -m pytest -q
```
